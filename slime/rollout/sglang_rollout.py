import asyncio
import copy
import inspect
import json
import logging
import math
import uuid
from argparse import Namespace
from collections.abc import Awaitable, Callable
from contextlib import contextmanager
from functools import partial
from typing import Any

import numpy as np
from tqdm import tqdm

from slime.backends.sglang_utils.server_control import abort_servers_until_idle, get_live_router_workers
from slime.data.attempts import record_segment_count
from slime.data.transport import discard_rollout_group, publish_rollout_async
from slime.observability.trace_utils import build_sglang_meta_trace_attrs, trace_function, trace_span
from slime.rollout.agentic import prepare_memory
from slime.rollout.base_types import RolloutFnEvalOutput, RolloutFnTrainOutput, finalize_rollout_groups
from slime.rollout.filter_hub.base_types import MetricGatherer, call_dynamic_filter, should_drop_dynamic_filter_output
from slime.rollout.retry import ResamplingBudget, invalid_reason
from slime.rollout.sample_hooks import apply_rollout_sample_hooks
from slime.utils.async_utils import AsyncPacer, run
from slime.utils.data import Dataset
from slime.utils.eval_config import EvalDatasetConfig
from slime.utils.http_utils import current_generation, get, get_rollout_num_engines, post
from slime.utils.misc import SingletonMeta, load_function
from slime.utils.processing_utils import (
    build_processor_kwargs,
    encode_image_for_rollout_engine,
    load_processor,
    load_tokenizer,
)
from slime.utils.types import Sample

from .rm_hub import async_rm, batched_async_rm

__all__ = ["generate_rollout", "get_model_url"]

logger = logging.getLogger(__name__)

_PROCESSOR_PROMPT_KEYS = {"input_ids", "attention_mask"}


def _prepare_prompt_ids(sample: Sample, tokenizer, processor: Any) -> list[int]:
    raw_multimodal_inputs = sample.multimodal_inputs or {}
    has_multimodal_inputs = any(value is not None for value in raw_multimodal_inputs.values())
    reuse_existing_input_ids = bool(sample.tokens) and (
        sample.multimodal_train_inputs is not None or not has_multimodal_inputs
    )

    if processor and has_multimodal_inputs and not reuse_existing_input_ids:
        processor_output = processor(text=sample.prompt, **build_processor_kwargs(raw_multimodal_inputs))
        prompt_ids = processor_output["input_ids"][0]
        if sample.multimodal_train_inputs is None:
            sample.multimodal_train_inputs = {
                k: v for k, v in processor_output.items() if k not in _PROCESSOR_PROMPT_KEYS
            } or None
        return prompt_ids

    if reuse_existing_input_ids:
        return sample.tokens

    return tokenizer.encode(sample.prompt, add_special_tokens=False)


def get_model_url(args: Namespace, model_name: str, endpoint: str = "/generate") -> str:
    """Return the router URL for a named model.

    Use this in custom rollout functions to route requests to a specific
    model when multiple models are deployed via ``--sglang-config``::

        url = get_model_url(args, "ref", "/generate")
        resp = await post(url, json=payload)

    Falls back to the default router if *model_name* is not found or
    ``sglang_model_routers`` is not set.
    """
    routers = getattr(args, "sglang_model_routers", None)
    if routers and model_name in routers:
        ip, port = routers[model_name]
        return f"http://{ip}:{port}{endpoint}"
    return f"http://{args.sglang_router_ip}:{args.sglang_router_port}{endpoint}"


class GenerateState(metaclass=SingletonMeta):
    """
    The global state for the generation process.
    """

    def __init__(self, args: Namespace, *, concurrency: int | None = None) -> None:
        # persistent state for the generation process
        self.args = args
        self.tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
        self.processor = load_processor(args.hf_checkpoint, trust_remote_code=True)

        self.semaphore = asyncio.Semaphore(
            concurrency if concurrency is not None else args.sglang_server_concurrency * get_rollout_num_engines(args)
        )
        self.generation_pacer = AsyncPacer()
        self.sampling_params: dict[str, Any] = dict(
            temperature=args.rollout_temperature,
            top_p=args.rollout_top_p,
            top_k=args.rollout_top_k,
            max_new_tokens=args.rollout_max_response_len,
            stop=args.rollout_stop,
            stop_token_ids=args.rollout_stop_token_ids,
            skip_special_tokens=args.rollout_skip_special_tokens,
            no_stop_trim=True,
            spaces_between_special_tokens=False,
        )
        if args.rollout_top_p != 1.0:
            self.sampling_params["custom_params"] = {"return_top_p_token_ids": True}

        if getattr(args, "sglang_enable_deterministic_inference", False):
            sampling_seed_base = args.rollout_seed
            self.group_sampling_seeds = [sampling_seed_base + i for i in range(args.n_samples_per_prompt)]

        # dp rank balancing
        self.dp_counts = [0] * (args.sglang_dp_size or 1)
        self.dp_rank = 0

        self.reset()

    @contextmanager
    def dp_rank_context(self):
        candidates = [i for i, count in enumerate(self.dp_counts) if count == min(self.dp_counts)]
        dp_rank = int(np.random.choice(candidates))
        self.dp_counts[dp_rank] += 1
        self.dp_rank = dp_rank
        try:
            yield dp_rank
        finally:
            self.dp_counts[dp_rank] -= 1
            assert self.dp_counts[dp_rank] >= 0

    def reset(self) -> None:
        self.generation_pool = None
        self.remaining_batch_size = 0
        self.pendings = set()
        self.aborted = False
        self.cancellable_tasks = set()
        self.active_server_generations = 0

    def submit_generate_tasks(self, samples: list[list[Sample]]) -> None:
        for group in samples:
            self.pendings.add(
                asyncio.create_task(
                    # submit a group of samples as a single task.
                    generate_and_rm_group(
                        self.args,
                        group,
                        sampling_params=self.sampling_params.copy(),
                        evaluation=False,
                        memory_prepared=True,
                    )
                )
            )
        self.remaining_batch_size += len(samples)


async def generate(args: Namespace, sample: Sample, sampling_params: dict[str, Any]) -> Sample:
    """Generate using traditional SGLang router with token-based workflow"""
    if args.ci_test:
        assert isinstance(sample.prompt, str)

    state = GenerateState(args)
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"

    assert (
        sample.status == Sample.Status.PENDING or sample.status == Sample.Status.ABORTED
    ), f"Sample status is {sample.status}"

    prompt_ids = _prepare_prompt_ids(sample, state.tokenizer, state.processor)

    sampling_params["max_new_tokens"] -= sample.response_length

    assert (
        sampling_params["max_new_tokens"] >= 0
    ), f"max_new_tokens: {sampling_params['max_new_tokens']} should not be less than 0"
    if sampling_params["max_new_tokens"] == 0:
        sample.status = Sample.Status.TRUNCATED
        return sample

    # Prepare payload for sglang server
    payload = {
        "sampling_params": sampling_params,
        "return_logprob": True,
    }

    from slime.utils.score_centering import score_centering_request

    payload.update(score_centering_request(args, sampling_params))
    if args.use_rollout_routing_replay:
        payload["return_routed_experts"] = True
        if sample.response_length:
            captured = sample.get_rollout_routed_experts_length()
            if captured != len(sample.tokens) - 1:
                raise ValueError(
                    f"R3 continuation {sample.index} has {captured} routes, expected {len(sample.tokens) - 1}; "
                    "refusing to overwrite missing historical routing with a different policy"
                )
            payload["routed_experts_start_len"] = captured

    images = sample.multimodal_inputs.get("images") if sample.multimodal_inputs else None
    if images:
        payload["image_data"] = [encode_image_for_rollout_engine(image) for image in images]
        # For single-turn multimodal requests, send text so SGLang expands the
        # image placeholders with its own processor rules.
        payload["text"] = sample.prompt
    else:
        payload["input_ids"] = prompt_ids

    if not sample.tokens:
        sample.tokens = prompt_ids

    # Use session_id for consistent hashing routing (SGLang Model Gateway)
    headers = None
    if sample.session_id:
        if getattr(args, "router_policy", None) == "consistent_hashing":
            headers = {"X-SMG-Routing-Key": sample.session_id}

    with trace_span(sample, "sglang_generate", attrs={"max_new_tokens": sampling_params["max_new_tokens"]}) as span:
        if pool := getattr(state, "generation_pool", None):
            if "input_ids" not in payload:
                raise ValueError("Length pool requires exact prompt token IDs")
            output, details = await pool.generate(payload)
            sample.metadata = dict(sample.metadata or {}, generation=details)
        else:
            output = await post(
                url,
                payload,
                headers=headers,
                score_centering_top_k=(
                    (0 if args.rollout_top_p < 1 else args.score_centering_top_k)
                    if getattr(args, "use_score_centering", False)
                    else None
                ),
            )
        span.update(build_sglang_meta_trace_attrs(output["meta_info"]))

    if "routed_experts_start_len" in payload:
        start = payload["routed_experts_start_len"]
        # Community SGLang returns the requested slice without echoing its
        # offset. Keep the request's origin; Sample still checks the row count.
        returned_start = output["meta_info"].setdefault("routed_experts_start_len", start)
        if returned_start != start:
            raise ValueError(f"SGLang routed_experts_start_len differs from request: {returned_start} != {start}")

    if "output_token_logprobs" in output["meta_info"]:
        new_response_tokens = [item[1] for item in output["meta_info"]["output_token_logprobs"]]
        new_response_log_probs = [item[0] for item in output["meta_info"]["output_token_logprobs"]]
    else:
        new_response_tokens, new_response_log_probs = [], []

    sample.append_response_tokens(
        args,
        tokens=new_response_tokens,
        log_probs=new_response_log_probs,
        trainable=True,
        meta_info=output["meta_info"],
        text=output["text"],
    )

    return sample


async def _run_request_abortable_generate(
    state: GenerateState,
    sample: Sample,
    generate_call: Awaitable[Sample | list[Sample]],
) -> Sample | list[Sample]:
    task = asyncio.current_task()
    assert task is not None
    state.cancellable_tasks.add(task)
    try:
        return await generate_call
    except asyncio.CancelledError:
        if task in state.cancellable_tasks:
            raise
        sample.status = Sample.Status.ABORTED
        return sample
    finally:
        state.cancellable_tasks.discard(task)


async def _run_server_abort_generate(
    state: GenerateState,
    generate_call: Awaitable[Sample | list[Sample]],
) -> Sample | list[Sample]:
    state.active_server_generations += 1
    try:
        return await generate_call
    finally:
        state.active_server_generations -= 1


@trace_function("generate_and_rm", target="sample")
async def generate_and_rm(
    args: Namespace,
    sample: Sample | list[Sample],
    sampling_params: dict[str, Any],
    evaluation: bool = False,
) -> Sample | list[Sample]:
    # mask previous off-policy generation for partial rollout
    if args.partial_rollout and args.mask_offpolicy_in_partial_rollout and sample.response_length > 0:
        if current_generation.get() is not None and not hasattr(sample, "_generated_tokens"):
            sample._generated_tokens = sample.effective_response_length
        sample.loss_mask = [0] * sample.response_length

    # For samples with existing response, check if they're complete
    if sample.status == Sample.Status.COMPLETED or sample.status == Sample.Status.TRUNCATED:
        assert sample.response is not None
        if not args.group_rm:
            assert sample.reward is not None
        return sample

    state = GenerateState(args)

    if evaluation and getattr(args, "use_score_centering", False):
        args = copy.copy(args)
        args.use_score_centering = False

    # Custom generation and sample hooks may return freshly constructed Samples.
    # Their task authorization and requested configuration belong to the input.
    from slime.data.transport import inherit_queue_context

    queue_input = copy.copy(sample)
    if hasattr(sample, "_queue_lease") or hasattr(sample, "_queue_receipt"):
        queue_input.queue_generation_requests = list(getattr(sample, "queue_generation_requests", [])) + [
            {
                "sampling_params": copy.deepcopy(sampling_params),
                "generate_function": sample.generate_function_path or args.custom_generate_function_path,
                "input_index": sample.index,
                "input_group_index": sample.group_index,
            }
        ]

    # generate
    with trace_span(sample, "rollout_admission_wait"):
        await state.semaphore.acquire()
    try:
        with trace_span(sample, "rollout_pause_wait"):
            await state.generation_pacer.wait()
        if state.aborted:
            sample.status = Sample.Status.ABORTED
            return sample

        with state.dp_rank_context() as _:
            custom_func_path = sample.generate_function_path or args.custom_generate_function_path
            pooled = getattr(state, "generation_pool", None) is not None
            if pooled and custom_func_path and args.rollout_backup_delay_s is not None:
                raise ValueError("Backup requests are forbidden for custom generators")
            generate_func = load_function(custom_func_path) if custom_func_path is not None else generate

            if custom_func_path is not None and "evaluation" in inspect.signature(generate_func).parameters:
                generate_call = generate_func(args, sample, sampling_params, evaluation=evaluation)
            else:
                generate_call = generate_func(args, sample, sampling_params)

            sync_capture = custom_func_path is not None and getattr(args, "sync_policy_binding", False)
            tracked = custom_func_path is not None and (current_generation.get() is not None or sync_capture)
            if tracked:
                from slime.rollout.sglang_progress import request_histories, restore_generation_versions

                histories = []
                binding = request_histories.set(histories)
                if sync_capture:
                    from slime.utils.http_utils import sync_student_requests

                    urls = {get_model_url(args, getattr(args, "model_name", None))}
                    urls.update(getattr(args, "sync_student_urls", ()))
                    sync_token = sync_student_requests.set((urls, histories, state.generation_pool) if pooled else (urls, histories))
            try:
                if pooled or getattr(generate_func, "abort_mode", None) == "request":
                    sample = await _run_request_abortable_generate(state, sample, generate_call)
                else:
                    sample = await _run_server_abort_generate(state, generate_call)
            finally:
                if tracked:
                    request_histories.reset(binding)
                    if sync_capture:
                        sync_student_requests.reset(sync_token)
            if pooled and custom_func_path and not histories and not state.aborted:
                segments = sample if isinstance(sample, list) else [sample]
                if any(s.response_length and not invalid_reason(s) for s in segments):
                    raise ValueError("Custom generator bypassed the length pool. Use slime.utils.http_utils.post.")
            if tracked and histories:
                restore_generation_versions(sample, histories)
    finally:
        state.semaphore.release()

    if not evaluation:
        record_segment_count(sample)
    sample = inherit_queue_context(queue_input, sample)
    sample = await apply_rollout_sample_hooks(args, sample, evaluation=evaluation)
    sample = inherit_queue_context(queue_input, sample)

    # for the rm that need the whole group, we will not do the rm here
    if args.group_rm:
        return sample

    if isinstance(sample, list):
        samples = sample
        if any(invalid_reason(segment) for segment in samples):
            return samples

        samples_need_reward = [sample for sample in samples if sample.reward is None]
        if not samples_need_reward:
            return samples
        with trace_span(samples_need_reward, "reward_model"):
            rewards = await batched_async_rm(args, samples_need_reward)
        if len(rewards) != len(samples_need_reward):
            raise ValueError("Reward count does not match the number of unscored samples")
        for sample, reward in zip(samples_need_reward, rewards, strict=True):
            sample.reward = reward
        return samples
    else:
        if invalid_reason(sample):
            return sample
        # Some custom generate paths may have already filled the reward.
        if sample.reward is None:
            with trace_span(sample, "reward_model"):
                sample.reward = await async_rm(args, sample)

    return sample


@trace_function(
    "generate_and_rm_group",
    target="group",
    attrs_getter=lambda args, group, sampling_params, evaluation=False, **kwargs: {"group_size": len(group)},
)
async def generate_and_rm_group(
    args: Namespace,
    group: list[Sample | list[Sample]],
    sampling_params: dict[str, Any],
    evaluation: bool = False,
    *,
    memory_prepared: bool = False,
) -> list[Sample | list[Sample]]:
    # ``generate_and_rm`` may return either a ``Sample`` or a ``list[Sample]``
    # depending on whether the ``--custom-generate-function-path`` callable
    # emits one trainable sample or several (e.g. multi-turn agent rollouts
    # that fan out into multiple prefix-chained samples). The asyncio.gather
    # below preserves whichever shape each task produced, so the group is
    # ``list[Sample]`` for plain rollouts and ``list[list[Sample]]`` for
    # the fan-out case.
    state = GenerateState(args)

    if state.aborted:
        return group

    # The synchronous collector prepares the whole batch at once. Independent
    # async workers receive a single group and prepare it before adding seeds.
    if not memory_prepared:
        await prepare_memory(args, group, sampling_params, evaluation=evaluation)

    # Retried groups can retain completed segmented trajectories. Their tokens,
    # rewards, masks, sessions, and weight versions must survive unchanged.
    for sample in group:
        if isinstance(sample, list):
            if not sample or any(
                segment.status not in (Sample.Status.COMPLETED, Sample.Status.TRUNCATED)
                or (not args.group_rm and segment.reward is None)
                for segment in sample
            ):
                raise ValueError("Only completed segmented trajectories can be retained in a retry group")
            continue
        if sample.session_id is None:
            sample.session_id = str(uuid.uuid4())

    tasks = {}
    for idx, sample in enumerate(group):
        if isinstance(sample, list):
            continue
        current_sampling_params = sampling_params.copy()
        if getattr(args, "sglang_enable_deterministic_inference", False):
            seed = state.group_sampling_seeds[idx]
            current_sampling_params["sampling_seed"] = seed
        tasks[idx] = asyncio.create_task(generate_and_rm(args, sample, current_sampling_params, evaluation=evaluation))
        if (progress := current_generation.get()) is not None:
            tasks[idx].add_done_callback(partial(progress.completed, idx))

    results = await _gather_tasks(list(tasks.values()))
    group = list(group)
    for idx, result in zip(tasks, results, strict=True):
        group[idx] = result

    # for the rm that need the whole group, we will do the rm here
    if not state.aborted and args.group_rm:
        with trace_span(group, "group_reward_model"):
            rewards = await batched_async_rm(args, group)
        for sample, reward in zip(group, rewards, strict=True):
            sample.reward = reward

    return group


async def _gather_tasks(tasks):
    """Keep input order and drain siblings before propagating a failed attempt."""
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def abort(args: Namespace, rollout_id: int) -> list[list[Sample]]:
    aborted_samples = []

    state = GenerateState(args)
    assert not state.aborted
    state.aborted = True

    cancellable_tasks = list(state.cancellable_tasks)
    state.cancellable_tasks.difference_update(cancellable_tasks)
    for task in cancellable_tasks:
        task.cancel()

    if state.active_server_generations:
        router_url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}"
        if args.rollout_external:
            workers = (await get(f"{router_url}/workers"))["workers"]
        else:
            # The manager's final health check runs only after this function
            # returns. Prune dead URLs now so abort/drain itself can finish.
            workers = await get_live_router_workers(router_url, timeout=args.rollout_health_check_timeout)
        urls = [worker["url"] for worker in workers]
        await abort_servers_until_idle(urls)

    await asyncio.gather(*cancellable_tasks, return_exceptions=True)

    # make sure all the pending tasks are finished
    count = 0
    while state.pendings:
        done, state.pendings = await asyncio.wait(state.pendings, return_when=asyncio.FIRST_COMPLETED)

        if not args.partial_rollout:
            continue

        # for partial rollout, collect the partial samples into the data buffer
        for task in done:
            group = task.result()
            if not any(sample.status == Sample.Status.ABORTED and sample.response_length > 0 for sample in group):
                continue
            for sample in group:
                if sample.response and "start_rollout_id" not in sample.metadata:
                    sample.metadata["start_rollout_id"] = rollout_id
            aborted_samples.append(group)
            count += len(group)

    if args.partial_rollout:
        logger.info(f"Collected {count} partial samples into the data buffer")

    return aborted_samples


async def generate_rollout_async(
    args: Namespace, rollout_id: int, data_source: Callable[[int], list[list[Sample]]]
) -> tuple[RolloutFnTrainOutput, list[list[Sample]]]:
    """An example to implement the generate_rollout function for an rule based rm rollout generation.

    Args:
        args: the whole args
        rollout_id: int, the id of the rollout, used for deterministic data generation
        data_source: the data source to fetch

    Returns:
        tuple[RolloutFnTrainOutput, list[list[Sample]]]:
            - data: a list of groups of samples generated by the rollout, length equals `rollout_batch_size`
            - aborted_samples: any partial groups collected during abort when partial_rollout is enabled
    """

    state = GenerateState(args)
    reader = getattr(data_source, "__self__", None)
    controller = getattr(reader, "controller", None)

    # instantiate data filters
    dynamic_filter = (
        load_function(args.dynamic_sampling_filter_path) if args.dynamic_sampling_filter_path is not None else None
    )

    metric_gatherer = MetricGatherer()

    # target_data_size is the total number of valid samples to get
    target_data_size = args.rollout_batch_size

    data = []
    all_data = []
    # The legacy all-samples hook can mutate selected and rejected groups.
    # Preserve those objects until it runs; otherwise keep only stored refs.
    keep_all_samples = args.rollout_all_samples_process_path is not None
    do_print = True
    # Evaluation may have initialized the singleton with a copy of the args
    # (including an older publication ID and different RM settings).
    state.args = args
    initial = max(target_data_size, args.over_sampling_batch_size)
    budget = ResamplingBudget(args, rollout_id, initial_surplus=initial - target_data_size)
    quarantine = getattr(args, "quarantine_failed_attempts", False)
    rejected = []
    quarantined = admitted = 0
    available = initial + budget.max_extra
    pbar = tqdm(total=target_data_size * args.n_samples_per_prompt, desc="Rollout generation")
    try:
        pool = None
        if getattr(args, "rollout_length_pools", False):
            from slime.rollout.generation_pool import GenerationPool

            pool = state.generation_pool = await GenerationPool.discover(args)
        while len(data) < target_data_size:
            while state.remaining_batch_size < target_data_size:
                count = min(args.over_sampling_batch_size, available)
                if count <= 0:
                    budget.exhausted("total resampling")
                if hasattr(reader, "get_samples_async"):
                    samples = await reader.get_samples_async(count)
                else:
                    samples = data_source(count)
                if not samples:
                    budget.exhausted("empty data source")
                if len(samples) > count:
                    raise ValueError(f"Data source returned {len(samples)} groups for a request of {count}")
                available -= len(samples)
                await prepare_memory(
                    args, (s for group in samples if group for s in group), getattr(state, "sampling_params", {})
                )
                state.submit_generate_tasks(samples)

            # Leave unprocessed tasks in pendings so exceptions cannot orphan them.
            done, _ = await asyncio.wait(state.pendings, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                state.pendings.remove(task)
                group = task.result()
                if len(group) != args.n_samples_per_prompt:
                    raise ValueError(f"Expected {args.n_samples_per_prompt} attempts, got {len(group)}")
                if keep_all_samples:
                    all_data.append(group)

                if quarantine:
                    from slime.rollout.filter_hub.base_types import DynamicFilterOutput
                    from slime.rollout.quarantine import bind_group, isolate

                    kept, receipt = isolate(args, group)
                    if len(kept) < 2:
                        failures = tuple((d["reason"], d.get("evidence")) for d in receipt["failed"])
                        verdict = DynamicFilterOutput(False, "too_few_valid_draws", failures=failures)
                    else:
                        verdict = call_dynamic_filter(dynamic_filter, args, kept)
                else:
                    verdict = call_dynamic_filter(dynamic_filter, args, group)
                metric_gatherer.on_group_completed(verdict)
                if should_drop_dynamic_filter_output(
                    verdict, remaining_batch_size=state.remaining_batch_size, target_data_size=target_data_size
                ):
                    if not keep_all_samples:
                        await asyncio.to_thread(
                            discard_rollout_group,
                            group,
                            args,
                            verdict.reason or "dynamic_filter",
                            controller=controller,
                        )
                    metric_gatherer.on_dynamic_filter_drop(reason=verdict.reason)
                    state.remaining_batch_size -= 1
                    if len(data) < target_data_size:
                        if quarantine:
                            rejected.append(dict(receipt, rejection=verdict.reason))
                        budget.reject(verdict)
                    continue

                if len(data) < target_data_size:
                    if quarantine:
                        bind_group(kept, receipt, rejected)
                        rejected.clear()
                        quarantined += len(receipt["failed"])
                        admitted += len(kept)
                        group = kept
                    budget.accept()
                    sample = group[0][0] if isinstance(group[0], list) else group[0]
                    if do_print:
                        logger.info("First accepted rollout group: index=%s reward=%s", sample.index, sample.reward)
                        do_print = False
                    if args.rollout_data_transport == "straw" and not keep_all_samples:
                        group = await publish_rollout_async(group, args, rollout_id, group=True, controller=controller)
                    data.append(group)
                    pbar.update(args.n_samples_per_prompt)

        aborted_samples = await abort(args, rollout_id)
    except BaseException:
        # A failed rollout has no partially accepted batch to resume. Do not
        # wait for a new server request when a service is already unavailable.
        state.aborted = True
        for task in state.pendings:
            task.cancel()
        await asyncio.gather(*state.pendings, return_exceptions=True)
        raise
    finally:
        pbar.close()
        state.reset()

    assert len(data) == args.rollout_batch_size, f"Got {len(data)} samples, expected {args.rollout_batch_size}"
    if keep_all_samples:
        data.sort(key=lambda group: group[0][0].index if isinstance(group[0], list) else group[0].index)
        all_data.sort(key=lambda group: group[0][0].index if isinstance(group[0], list) else group[0].index)
        if args.rollout_sample_filter_path is not None:
            load_function(args.rollout_sample_filter_path)(args, data)
        process_func = load_function(args.rollout_all_samples_process_path)
        process_func(args, all_data, data_source)
        if args.rollout_data_transport == "straw":
            data = [
                await publish_rollout_async(group, args, rollout_id, group=True, controller=controller)
                for group in data
            ]
            data = await publish_rollout_async(data, args, rollout_id)
        output = RolloutFnTrainOutput(samples=data, metrics=metric_gatherer.collect())
    elif args.rollout_sample_filter_path is not None:
        # Preserve the calling thread/context of custom batch hooks.
        output = finalize_rollout_groups(args, rollout_id, data, metric_gatherer.collect(), controller=controller)
    else:
        output = await asyncio.to_thread(
            finalize_rollout_groups, args, rollout_id, data, metric_gatherer.collect(), controller=controller
        )
    if pool is not None:
        output.metrics.update({f"rollout/pool/{key}": value for key, value in pool.metrics.items()})
    if quarantine:
        output.metrics.update({"rollout/quarantined_attempts": quarantined, "rollout/effective_attempts": admitted,
                               "rollout/actual_k_mean": admitted / len(data)})
    return output, aborted_samples


EVAL_PROMPT_DATASET = {}


async def eval_rollout(args: Namespace, rollout_id: int) -> tuple[RolloutFnEvalOutput, list[list[Sample]]]:
    assert not args.group_rm, "Group RM is not supported for eval rollout"

    coros = []
    for dataset_cfg in getattr(args, "eval_datasets", []) or []:
        coros.append(eval_rollout_single_dataset(args, rollout_id, dataset_cfg))
    results_list = await _gather_tasks([asyncio.create_task(coro) for coro in coros])
    results = {}
    for r in results_list:
        results.update(r)
    return RolloutFnEvalOutput(data=results), []


def _eval_attempt(result, index, group_index, reward_key):
    """One result per original call, independent of IDs supplied by a generator."""
    segments = result if isinstance(result, list) else [result]
    if not segments:
        raise ValueError(f"Empty evaluation attempt {index}")
    for position, segment in enumerate(segments):
        if reason := invalid_reason(segment, reward_key):
            raise ValueError(
                f"Invalid evaluation attempt {index}: {reason}, {(segment.metadata or {}).get('rollout_record')}"
            )
        value = segment.reward
        if reward_key:
            value = value.get(reward_key) if isinstance(value, dict) else None
        if value is None or not isinstance(value, (int, float, np.number)) or not math.isfinite(value):
            raise ValueError(f"Invalid reward for evaluation attempt {index}")
        if position == 0:
            reward = value
        elif value != reward:
            raise ValueError(f"Inconsistent segment rewards in evaluation attempt {index}")
    sample = copy.copy(segments[-1])
    sample.index, sample.group_index = index, group_index
    if isinstance(result, list):
        sample.metadata = dict(sample.metadata or {})
        sample.metadata.setdefault("episode_segments", len(segments))
        sample.metadata.setdefault("episode_output_tokens", sum(s.response_length for s in segments))
        if any(s.status == Sample.Status.TRUNCATED for s in segments):
            sample.status = Sample.Status.TRUNCATED
    return sample


async def eval_rollout_single_dataset(
    args: Namespace, rollout_id: int, dataset_cfg: EvalDatasetConfig
) -> dict[str, dict[str, Any]]:
    """An example to implement the eval_rollout function for an rule based rm rollout generation.

    Args:
        args: the whole args
        rollout_id: int, the id of the rollout, used for deterministic data generation
        dataset_cfg: configuration of the dataset
    """
    assert not args.group_rm, "Group RM is not supported for eval rollout"

    global EVAL_PROMPT_DATASET

    eval_multimodal_keys = (
        dataset_cfg.multimodal_keys if dataset_cfg.multimodal_keys is not None else args.multimodal_keys
    )
    eval_apply_chat_template = (
        dataset_cfg.apply_chat_template if dataset_cfg.apply_chat_template is not None else args.apply_chat_template
    )
    eval_apply_chat_template_kwargs = (
        dataset_cfg.apply_chat_template_kwargs
        if dataset_cfg.apply_chat_template_kwargs is not None
        else args.apply_chat_template_kwargs
    )

    cache_key = dataset_cfg.cache_key + (
        args.hf_checkpoint,
        eval_apply_chat_template,
        json.dumps(eval_multimodal_keys, sort_keys=True) if eval_multimodal_keys is not None else None,
        (
            json.dumps(eval_apply_chat_template_kwargs, sort_keys=True)
            if eval_apply_chat_template_kwargs is not None
            else None
        ),
    )
    if cache_key not in EVAL_PROMPT_DATASET:
        tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
        processor = load_processor(args.hf_checkpoint, trust_remote_code=True)
        EVAL_PROMPT_DATASET[cache_key] = Dataset(
            path=dataset_cfg.path,
            tokenizer=tokenizer,
            processor=processor,
            max_length=args.eval_max_prompt_len,
            prompt_key=dataset_cfg.input_key,
            label_key=dataset_cfg.label_key,
            multimodal_keys=eval_multimodal_keys,
            metadata_key=dataset_cfg.metadata_key,
            tool_key=dataset_cfg.tool_key,
            apply_chat_template=eval_apply_chat_template,
            apply_chat_template_kwargs=eval_apply_chat_template_kwargs,
        )
    dataset = EVAL_PROMPT_DATASET[cache_key]

    base_sampling_params = dict(
        temperature=dataset_cfg.temperature,
        top_p=dataset_cfg.top_p,
        top_k=dataset_cfg.top_k,
        max_new_tokens=dataset_cfg.max_response_len,
        stop=dataset_cfg.stop if dataset_cfg.stop is not None else args.rollout_stop,
        stop_token_ids=(
            dataset_cfg.stop_token_ids if dataset_cfg.stop_token_ids is not None else args.rollout_stop_token_ids
        ),
        skip_special_tokens=(
            dataset_cfg.skip_special_tokens
            if dataset_cfg.skip_special_tokens is not None
            else args.rollout_skip_special_tokens
        ),
        no_stop_trim=dataset_cfg.no_stop_trim if dataset_cfg.no_stop_trim is not None else True,
        spaces_between_special_tokens=False,
    )
    if dataset_cfg.repetition_penalty is not None:
        base_sampling_params["repetition_penalty"] = dataset_cfg.repetition_penalty
    min_new_tokens = dataset_cfg.min_new_tokens
    if min_new_tokens is None:
        min_new_tokens = getattr(args, "eval_min_new_tokens", None)
    if min_new_tokens is not None:
        base_sampling_params["min_new_tokens"] = min_new_tokens

    attempts = []
    k = dataset_cfg.n_samples_per_eval_prompt
    if not isinstance(k, int) or k < 1:
        raise ValueError("n_samples_per_eval_prompt must be positive")
    for group_index, prompt_sample in enumerate(dataset.samples):
        for _ in range(k):
            sample = copy.deepcopy(prompt_sample)
            sample.index = len(attempts)
            sample.group_index = group_index
            sample.metadata = dataset_cfg.inject_metadata(getattr(sample, "metadata", None))
            sample.custom_rm_path = dataset_cfg.custom_rm_path
            sample.generate_function_path = getattr(dataset_cfg, "custom_generate_function_path", None)
            attempts.append(sample)
    await prepare_memory(args, attempts, base_sampling_params, evaluation=True)
    reward_key = args.eval_reward_key or args.reward_key

    async def evaluate(index, sample):
        params = base_sampling_params.copy()
        if getattr(args, "sglang_enable_deterministic_inference", False):
            params["sampling_seed"] = args.rollout_seed + index % k
        result = await generate_and_rm(args, sample, sampling_params=params, evaluation=True)
        attempt = _eval_attempt(result, index, index // k, reward_key)
        pbar.update(1)
        return attempt

    with tqdm(total=len(attempts), desc=f"Eval {dataset_cfg.name}") as pbar:
        data = await _gather_tasks([asyncio.create_task(evaluate(i, sample)) for i, sample in enumerate(attempts)])
    return {
        dataset_cfg.name: {
            "n_samples_per_eval_prompt": k,
            "rewards": [sample.reward if not reward_key else sample.reward[reward_key] for sample in data],
            "truncated": [sample.status == Sample.Status.TRUNCATED for sample in data],
            "samples": data,
        }
    }


def generate_rollout(
    args: Namespace, rollout_id: int, data_source: Any, evaluation: bool = False
) -> RolloutFnTrainOutput | RolloutFnEvalOutput:
    """An example to implement the generate_rollout function for an rule based rm rollout generation.

    Args:
        args: the whole args
        rollout_id: int, the id of the rollout, used for deterministic data generation
        data_source: the data source to get and store samples
        evaluation: bool, whether the rollout is for evaluation or not

    Returns:
        RolloutFnTrainOutput | RolloutFnEvalOutput: the output of the rollout
    """
    if evaluation:
        output, _ = run(eval_rollout(args, rollout_id))
        return output

    output, aborted_samples = run(generate_rollout_async(args, rollout_id, data_source.get_samples))
    if aborted_samples:
        data_source.add_samples(aborted_samples)
    return output
