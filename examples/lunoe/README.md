# LUNOE-2B 在 Slime 0.4.0 上的 GRPO 验收

适用于 LUNOE-SFT-v5-retrain-18999、Megatron Core ae76c60e6 和本仓库的 SGLang 0.5.21。以下命令从仓库根目录执行。转换用 1 张卡，训练用 2 张独占 GPU，分别运行 learner 和 rollout。请勿把示例指向正在做筛选的服务。

## 准备与转换

```bash
source /root/miniconda3/bin/activate slime-0.4.0
export HF=/mnt/nfs_shared/milu/models/lunoe2b
export REF=/mnt/nfs_shared/datasets/scaffold/slime_lunoe_support_20261217/reference
export VIEW=$PWD/local/lunoe-2b
source examples/lunoe/env.sh
CUDA_VISIBLE_DEVICES=0 ROUNDTRIP=1 bash examples/lunoe/convert.sh
```

`VIEW` 需为新目录。脚本不改源目录，结果包含以下文件。

- `learner/` 供 `--hf-checkpoint` 使用。环境中的 Transformers 5.12.1 缺少官方配置导入的 `remap_legacy_layer_types`。这里用只读配置类 `LUNOEConfig` 解析原字段，保留原 tokenizer，权重通过符号链接复用。
- `rollout/` 保留 `LUNOEForCausalLM` 架构。SGLang 在加载模型之前就按配置类选择混合缓存，因此此处使用 `qwen3_5_text` 配置、8 个展开的 KV 头和 18 层 GDN。两个目录不同，需要在生成的 `sglang.yaml` 中显式设置 `update_weights: true`。
- `torch_dist/release/` 为 Megatron 检查点。原词表为 248059，训练补到 248320，屏蔽尾部 261 个 logits 并截去导出权重中的填充行。输入和输出共享 embedding，不启用 MTP。
- 设置 `ROUNDTRIP=1` 会生成 `returned/`，用原始 HF 资产和导出的张量检查 338 个键、类型、形状与原始字节。未启用从原目录补缺失权重的选项。HF 导出保留官方模型代码，其默认推理仍遵循官方公式。

只需直接加载 HF 权重时，可用 `python examples/lunoe/prepare_rollout.py "$HF" "$VIEW"` 代替转换，并在训练时省略 `LOAD`。两个配置目录和源权重必须对使用它们的节点可见。

## 训练与对照

```bash
set -o pipefail
CUDA_VISIBLE_DEVICES=0,1 MODEL=lunoe LOAD="$VIEW/torch_dist" bash examples/lunoe/run-grpo.sh 2>&1 | tee "$VIEW/lunoe.log"
CUDA_VISIBLE_DEVICES=0,1 MODEL=qwen bash examples/lunoe/run-grpo.sh 2>&1 | tee "$VIEW/qwen.log"
python examples/lunoe/compare_grpo.py "$VIEW/lunoe.log" "$VIEW/qwen.log"
```

脚本使用独立本地 Ray、BF16、TP=PP=CP=1、3 个 rollout、每步 2 题 × 4 条回答、最大生成 1024 token、温度 1、学习率 1e-6。启用 `enable_thinking=true`。示例奖励为答案数字命中减去长度惩罚，仅用于检查反向传播。两组使用相同题目、种子和超参，实际采样序列随模型而异。Qwen 对照使用原始 `scripts/models/qwen3.5-2B.sh` 和 `QWEN_HF`（默认 `/mnt/nfs_shared/models/Qwen3.5-2B`）。

LUNOE 使用 `scripts/models/lunoe-2B.sh` 的 `get_lunoe_spec` 和输出层掩码。训练脚本为 SGLang 设置 `SGLANG_EXTERNAL_MODEL_PACKAGE=slime_plugins.lunoe_sglang`。使用既有 Ray 集群时，需让 rollout worker 也继承此变量及 PYTHONPATH。

- `--check-weight-update-equal` 在初始同步前对 SGLang 权重做快照并重置，收到 Megatron 权重后逐个比较。
- 新增的 `--check-final-weight-update-equal` 默认关闭。示例在最后一次同步后、暂停采样时，对已训练权重重复快照、重置、重新推送和比较。它会额外发布一次权重版本，不增加 optimizer step，仅用于独占的同步 GRPO 验收。
- 原版 Qwen3.5 对照只比训练指标。其 SGLang 服务加载了视觉塔和 mRoPE 辅助缓冲区，文本 learner 不发送这些张量，故全模型重置校验不能用作纯文本对照。没有修改 Qwen 模型或跳过 LUNOE 的任何参数。

## 对照 fp32 参考值

```bash
source examples/lunoe/env.sh
source scripts/models/lunoe-2B.sh
for cp in 1 2; do
  CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node="$cp" examples/lunoe/validate.py megatron \
    --reference "$REF/hf_reference.json" "${MODEL_ARGS[@]}" --hf-checkpoint "$VIEW/learner" \
    --attention-backend flash --seq-length 16384
done
```

单独启动外部模型服务。用另一终端在同一环境下运行最后一条命令，完成后关闭该测试服务。

```bash
SGLANG_EXTERNAL_MODEL_PACKAGE=slime_plugins.lunoe_sglang CUDA_VISIBLE_DEVICES=0 \
python -m sglang.launch_server --model-path "$VIEW/rollout" --host 127.0.0.1 --port 32019 \
  --trust-remote-code --dtype bfloat16 --attention-backend triton --disable-radix-cache \
  --disable-cuda-graph --mem-fraction-static 0.60 --chunked-prefill-size 2048 \
  --max-running-requests 4 --context-length 12000 --max-total-tokens 24576

python examples/lunoe/validate.py server --hf "$VIEW/learner" --reference "$REF/hf_reference.json"
```

每段独立要求平均绝对 logprob 差小于 0.05，top-1 一致率至少 97%。6 段合计 11508 个 next-token 位置。Megatron 一次拼接 6 段并在各段重置位置，CP=2 用对称分块。SGLang 逐段检查 prompt logprob 并做中英文 greedy 生成。0.5.21 的 `logprob_result_processor` 会把词表最后一个 ID 248058 在返回的 ID 字段显示为 0。验证脚本允许该显示差异，所有位置的 logprob 和 top-1 仍参与统计。

```bash
python -m pytest -q tests/test_lunoe.py tests/test_hf_to_megatron.py tests/test_qwen3_5_native_weights.py \
  tests/test_qwen3_5_vl_native.py tests/test_qwen3_linear_attention_cu_seqlens.py tests/test_megatron_tokenizer_init.py \
  tests/test_megatron_checkpoint.py tests/test_update_weight_factory.py
```

## 公式与边界

六个 MLA 层共享 `slime_plugins/models/lunoe_mla.py`。每头 256 维中，前 64 维做 NeoX RoPE，后 192 维做内容匹配。记 γ = 1 + k_norm.weight。训练和 rollout 同时将内容 Q、K 乘 γ，所以第 i 维对打分的贡献为 `q_i × content_i × η × γ_i² / 16`。官方普通推理分支只应用一次 γ，可能改变注意力分布和下一 token 概率。Slime 两侧均采用 packed 训练定义，不调用官方单次 γ 分支。

当前使用展开 KV 缓存。SGLang rollout 支持本次未量化、共享 embedding 的文本模型，要求 PP=1、DCP=1。未验证量化、投机解码、跨节点训练或长时间收敛。实测数字见 [验收记录](RESULTS.md)。
