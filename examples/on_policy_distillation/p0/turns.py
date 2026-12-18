def bridge(tokenizer, last):
    close = "" if last == tokenizer.convert_tokens_to_ids("<|im_end|>") else "<|im_end|>"
    text = (
        close
        + "\n<|im_start|>user\nCheck the solution. Give a brief correction if needed, then state your final answer.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    return text, tokenizer.encode(text, add_special_tokens=False)


async def two_turns(args, sample, sampling_params, evaluation=False):
    from slime.rollout.sglang_rollout import GenerateState, generate
    from slime.utils.http_utils import post
    from slime.utils.types import Sample

    params = dict(sampling_params, max_new_tokens=args.rollout_max_response_len // 2)
    sample = await generate(args, sample, params.copy())
    if sample.status == Sample.Status.ABORTED:
        return sample
    tok = GenerateState(args).tokenizer
    message, ids = bridge(tok, sample.tokens[-1])
    start = len(sample.tokens) - 1
    sample.append_response_tokens(args, tokens=ids, trainable=False, text=message, update_terminal_info=False)
    sample.status = Sample.Status.PENDING
    payload = dict(input_ids=sample.tokens, sampling_params=params, return_logprob=True)
    if args.use_rollout_routing_replay:
        assert sample.get_rollout_routed_experts_length() == start
        payload.update(return_routed_experts=True, routed_experts_start_len=start)
    result = await post(f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate", payload)
    meta = result["meta_info"]
    if args.use_rollout_routing_replay:
        assert meta.setdefault("routed_experts_start_len", start) == start
    pairs = meta["output_token_logprobs"]
    sample.append_response_tokens(
        args,
        tokens=[p[1] for p in pairs],
        log_probs=[p[0] for p in pairs],
        trainable=True,
        meta_info=meta,
        text=result["text"],
    )
    return sample
