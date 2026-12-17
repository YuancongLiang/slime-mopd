from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from slime_plugins.models.lunoe_mla import MLAProjection, gated_output, packed_positions

NUM_GPUS = 0
pytestmark = pytest.mark.unit


def tiny_config():
    return SimpleNamespace(
        hidden_size=12,
        num_attention_heads=4,
        mla_rank=5,
        mla_k_groups=2,
        head_dim=8,
        mla_v_decoder_heads=4,
        mla_rope_dim=4,
        mla_norm_mode="NRAD",
        rope_parameters={"rope_theta": 10000000},
        mla_nrad_eps=1e-6,
        mla_nrad_ratio_guard=4.0,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
    )


def test_packed_positions():
    cu = torch.tensor([0, 3, 3, 4, 9], dtype=torch.int32)
    assert packed_positions(cu, 9).tolist() == [0, 1, 2, 0, 0, 1, 2, 3, 4]


def test_gamma_squared_and_gradients():
    torch.manual_seed(4)
    cfg = tiny_config()
    mla = MLAProjection(cfg)
    with torch.no_grad():
        for param in mla.parameters():
            param.normal_(0, 0.3)
        mla.k_norm.weight.copy_(torch.tensor([0.5, -0.4, 0.2, 0.9, 1.0, -2.0, -0.25, 0.5]))
    x = torch.randn(5, 12, requires_grad=True)
    positions = torch.tensor([0, 1, 2, 3, 4])
    q, k, v, gate = mla(x, positions)
    logits = torch.einsum("ihd,jhd->hij", q, k)
    # Independent score oracle: apply gamma squared once, inside the dot product.
    query, expected_gate = (x @ mla.q_proj.weight.T).reshape(5, 4, 16).chunk(2, -1)
    query = F.rms_norm(query, (8,), 1 + mla.q_norm.weight, cfg.rms_norm_eps)
    c = x @ mla.down.T
    content = torch.einsum("tr,gdr->tgd", c, mla.uk)
    raw = torch.einsum("th,gdh->tgd", x, mla.wkr)
    ref = torch.einsum("th,gdh->tgd", x, mla.reference_wkc)
    inv = torch.rsqrt(torch.cat((ref, raw), dim=-1).square().mean(-1) + 1e-6)
    ratio = ref.norm(dim=-1) / content.norm(dim=-1)
    eta = torch.where(ratio <= 4, ratio, 1.0) * inv
    gamma = 1 + mla.k_norm.weight
    groups = torch.tensor([0, 0, 1, 1])

    def rotate(z):
        phase = positions[:, None, None] * torch.tensor([1, 1e7**-0.5])
        z1, z2 = z.chunk(2, dim=-1)
        value = torch.complex(z1, z2) * torch.polar(torch.ones_like(phase), phase)
        return torch.cat((value.real, value.imag), -1)

    rotary = rotate(raw * inv[..., None] * gamma[:4])
    expected = torch.einsum("ihd,jhd->hij", rotate(query[..., :4]), rotary[:, groups])
    expected += torch.einsum("ihd,jhd,d->hij", query[..., 4:], (content * eta[..., None])[:, groups], gamma[4:] ** 2)
    torch.testing.assert_close(logits, expected)
    torch.testing.assert_close(v, torch.einsum("tr,hdr->thd", c, mla.uv))
    torch.testing.assert_close(gate, expected_gate)
    attn = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), is_causal=True)
    gated_output(attn.transpose(0, 1), gate).square().mean().backward()
    for value in [x, *mla.parameters()]:
        assert value.grad is not None and torch.isfinite(value.grad).all() and value.grad.abs().sum() > 0


def test_nrad_guard_zero_content():
    mla = MLAProjection(tiny_config())
    with torch.no_grad():
        for p in mla.parameters():
            p.fill_(0.1)
        mla.uk.zero_()
    x = torch.ones(2, 12, requires_grad=True)
    _, k, _, _ = mla(x, torch.arange(2))
    assert torch.isfinite(k).all() and k[..., 4:].count_nonzero() == 0
    k.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_lunoe_weight_dispatch():
    from slime.backends.megatron_utils.hf_to_megatron import _LOADERS
    from slime.backends.megatron_utils.megatron_to_hf import convert_to_hf

    args = SimpleNamespace(
        q_lora_rank=None, vocab_size=7, hidden_size=12, num_attention_heads=4, num_query_groups=2, kv_channels=8
    )
    for name in [*MLAProjection(tiny_config()).state_dict(), "o_proj.weight"]:
        origin = f"model.layers.3.self_attn.{name}"
        key = f"module.module.decoder.layers.3.self_attention.mla.{name}"
        value = torch.randn(3, 4)
        reader = SimpleNamespace(get_tensor={origin: value}.__getitem__)
        loaded = _LOADERS["lunoe"](key, reader, tiny_config())
        [(hf_name, returned)] = convert_to_hf(args, "LUNOEConfig", key, loaded)
        assert hf_name == origin and torch.equal(value, returned)
    embed = torch.randn(10, 12)
    [(name, param)] = convert_to_hf(args, "LUNOEConfig", "module.module.embedding.word_embeddings.weight", embed)
    assert name == "model.embed_tokens.weight" and torch.equal(param, embed[:7])


def test_masked_padding_does_not_enter_softmax():
    from slime_plugins.models.lunoe import mask_vocab_padding

    x = torch.randn(2, 8, requires_grad=True)
    y = x * 1.0
    logits = mask_vocab_padding(y, 13, 1)
    torch.testing.assert_close(logits.softmax(-1)[:, :5], x[:, :5].softmax(-1))
    logits.log_softmax(-1)[:, 0].sum().backward()
    assert x.grad[:, 5:].count_nonzero() == 0


def test_views_preserve_source_and_enable_weight_updates(tmp_path):
    import json

    import yaml

    from examples.lunoe.prepare_rollout import prepare

    source = tmp_path / "hf"
    source.mkdir()
    original = dict(
        model_type="lunoe",
        architectures=["LUNOEForCausalLM"],
        num_attention_heads=8,
        num_key_value_heads=2,
        mla_k_groups=2,
        rope_parameters=dict(rope_theta=10_000_000),
        mtp_num_hidden_layers=1,
    )
    (source / "config.json").write_text(json.dumps(original))
    (source / "model.safetensors").write_bytes(b"weights")
    (source / "modeling_lunoe.py").write_text("raise RuntimeError")
    view = tmp_path / "view"
    prepare(source, view, 2, 1)
    assert json.loads((source / "config.json").read_text()) == original
    learner = json.loads((view / "learner/config.json").read_text())
    rollout = json.loads((view / "rollout/config.json").read_text())
    assert learner["model_type"] == "lunoe" and learner["num_key_value_heads"] == 2
    assert rollout["num_key_value_heads"] == 8 and rollout["mla_k_groups"] == 2
    assert rollout["architectures"] == original["architectures"] and not rollout["mtp_num_hidden_layers"]
    for folder in ("learner", "rollout"):
        assert (view / folder / "model.safetensors").samefile(source / "model.safetensors")
        assert not (view / folder / "modeling_lunoe.py").exists()
    [server] = yaml.safe_load((view / "rollout/sglang.yaml").read_text())["sglang"]
    assert server["update_weights"] and server["model_path"] == str(view / "rollout")
    with pytest.raises(FileExistsError):
        prepare(source, view, 2, 1)


def test_mtp_is_rejected_before_model_creation():
    from slime_plugins.models.lunoe import get_lunoe_spec

    with pytest.raises(ValueError, match="no MTP weights"):
        get_lunoe_spec(SimpleNamespace(enable_mtp_training=True), None)


@pytest.mark.parametrize(
    ("response", "correct"),
    [("42", False), ("42</think>41", False), ("</think>142", False), ("</think>答案是42。", True)],
)
def test_smoke_reward_requires_a_final_answer(response, correct):
    from examples.lunoe.reward import score

    sample = SimpleNamespace(response=response, label="42", response_length=10)
    assert score(sample) == float(correct) - 0.01
