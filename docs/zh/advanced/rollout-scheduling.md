# 同步、partial 与 distributed fully async rollout

关于分块策略头、非均匀节点、尾批、失败隔离和分池开关，见[长序列策略训练、调度与恢复](optional-training-controls.md)。

这是三个独立决定：**何时交给训练一个 batch**、**未完成的生成能否续跑**、**rollout 状态存在哪里**。{ref}`实验室 <lab>`用时间线展示组合效果，并导出真实参数。

| 选择 | 训练边界上的生成行为 | 未完成工作去哪里 |
|---|---|---|
| 同步基线 | 完成目标 batch，训练，更新权重 | 实验室基线不保留 partial |
| 同步 + partial rollout | 超采样，凑齐完整且被接受的组后停止剩余任务并训练 | 保存前缀，之后继续生成 |
| Fully async + object-store | 管理进程内的后台 worker 跨调用维持队列 | 返回的 aborted 组回到 data buffer |
| Fully async + straw | 符合条件的 Ray 节点各有生成进程，向全局 batch collector 供数 | 持久 tasks、partial/ready 组与打包张量 |

独立训推 GPU 使生成与训练可以重叠。Fully async 在权重发布前后仍需暂停接收新任务、协调进行中的工作，并没有消除所有同步点。straw 也可以搭配同步训练。

## 训练批次的完整性

同一题可以占多个题位。训练用 `Sample.group_index` 标识题位，用批内唯一的
`Sample.rollout_id` 标识一次尝试，后者缺省时沿用 `Sample.index`。
一次尝试可以有多段训练数据。段在 batch 内可以乱序，也可以分给不同 DP rank。

- 自定义生成器若返回带 `metadata.generation_segment` 的列表，Slime 会在样本钩子前记录
  `episode_segments`。直接提交扁平数据时请同时提供这两个整数，段号从 0 连续到总段数减一。
  旧接口没有这些字段时仍可用，框架无法凭空识别末段缺失。
- 奖励钩子和自定义转换前先校验身份、终态、判分、掩码和动作 logprob。
  正常截断和 0 分都可以训练。训练故障应通过 `rollout_error` 或失败状态报告。
  外部判分可以提供 `score_rollout_id`，以及可选的 `score_receipts` 列表。
  每条回执须包含 `rollout_id`、`slot`、`valid=true` 和原始 `score`，并匹配样本声明的
  `run_id`、`sample_id`、`attempt` 和 `request_id`。相同回执可以重达，冲突会中止批次。
  生成器应保留冲突回执供校验，按轨迹 ID 直接覆盖字典会丢失证据。
- 默认每个有组标识的 RL 题位需要 K 次完整尝试。显式启用 `--allow-partial-rollout-groups`
  后，组内奖励归一化按实际尝试数计算，缺段仍会报错。DP 按完整轨迹数划分优化器步，
  尾批无法整除时默认报错。`--allow-rollout-tail-drop` 可显式恢复旧的丢尾行为。
- GRPO 按轨迹共享有效动作数作为损失分母。GSPO 默认要求每条轨迹只有一个训练序列。
  如需沿用旧的逐段几何平均比率，显式指定 `--gspo-ratio-scope segment`。
  不同段各算一次比率可能改变裁剪方向和梯度。
- `--log-passrate` 在 DP 切分前按题位统计完整尝试。优先使用 `metadata.raw_reward`，
  缺省时使用塑形前的原始任务分。仅满分 1 计通过，部分分单列。
  题位有 n 次有效判分、c 次成功时，pass@k 为 $1-\binom{n-c}{k}/\binom{n}{k}$。
  仅对 $n\ge k$ 的题位求均值，同时报告 `coverage@k`、`missing_verdicts` 和
  `min_scored_per_slot`。全部题位都提供 `sample_id` 时另报题目等权的 `question_pass@k`。
  全词表 MOPD 的教师占位分不计入 pass@k。
- `--log-ppo-clip-stats` 按动作 token 统计正、负、零优势数量及越界率
  `ppo_clip/outside_rate`。实际裁剪率 `ppo_clip/cut_rate` 计正优势上界、负优势下界
  及启用 dual clip 时的负优势上限。计数在 TIS 前采集，沿 DP 和 CP 汇总后再相除。

## 同步 RL 的版本核验

在线同步 RL 可显式开启 `--sync-policy-binding`。每次发布需获得所有 learner rank 一致的版本，
再核对唯一可更新模型的所有引擎、端点和版本。在生成前后、训练入批前检查引擎集合及每段
`weight_versions`。一次发布推进一个版本，与 rollout 编号和一次 batch 内的优化器步数独立。
自定义后端须回传每次生成实际使用的版本，不能从训练步号推算。

该模式要求完整在线采样，不与 partial、fully async 或离线回放组合。全词表 MOPD 仍使用
自己的 `opd.sync_policy_binding`。严格恢复时，Straw 使用联合提交记录，普通数据源使用
`rollout/sync_policy_<rollout_id>.json`，其中记录发布版本、模型文件大小、关键元数据
和数据游标摘要。保存会等待模型写入完成。需要完整恢复时保留优化器和 RNG，并使用同一输入配置。
两种存储都校验输入、组批和优化器的关键启动参数。切换数据源、改动学习率或改变
Adam 状态重置选项时会列出不匹配的字段并阻止续训。检查依据是启动配置及保存清单，
不覆盖数据文件被原位替换、同大小张量分片被篡改等情况。
旧存档缺少核验记录、游标损坏或待回放批次来自旧版本时，严格模式会拒绝继续。

(partial)=
## Partial rollout 保存了什么？

A 组很快完成，B 组只生成了一段前缀。当**完整且被接受的组**已足够组成目标 batch 时，同步 sampler 可以中断剩余请求、训练、更新权重，然后从前缀继续 B。Partial rollout 复用已生成的工作，不是把未完成回复直接当作完整奖励样本训练。

```{mermaid}
sequenceDiagram
    participant S as SGLang
    participant Q as Buffer / straw
    participant T as Trainer
    S->>S: v0 下超采样多组
    S->>T: 目标数量的完整且被接受的组
    S->>Q: 未完成的 B：tokens + sampler metadata
    T->>S: 训练后发布 v1
    Q->>S: 从保存的前缀续跑 B
    S->>T: 完成的 B，可能跨 v0 / v1
```

实验室导出 `--partial-rollout`；同步配方还设置 `--over-sampling-batch-size 16`，目标 `--rollout-batch-size 8`。多采样一些组，才有机会先凑齐 batch，将慢组留下续跑。标准 sampler 按组判断完成，组内一个慢回答可能拖住该组；如果没有多余的进行中任务，可保留的 partial 可能很少。

假设前 $k$ 个 token 使用 $v_0$，后续使用 $v_1$，实际行为分布是：

$$
q(y\mid x)=\prod_{t=1}^{k}q_{v_0}(y_t\mid x,y_{<t})
\prod_{t=k+1}^{T}q_{v_1}(y_t\mid x,y_{<t}).
$$

每个 sampled token 的 log-prob 属于真正生成它的策略，R3 routes 与 SC sampler heads 也必须与这些 token 对齐。Token 级重要性比使用 $p_\theta(y_t\mid h_t)/q_{v(t)}(y_t\mid h_t)$，不能用一个当前 sampler 替代整条混合版本回复。见[重要性权重推导](policy-mismatch.md#tis)。

`--mask-offpolicy-in-partial-rollout` 在续跑时将已有前缀的 loss mask 置零。令 $t\le k$ 时 $m_t=0$、之后 $m_t=1$，token 目标变为 $\sum_t m_t\ell_t$，再按选择的规则归一化。它去掉旧 token 的 loss 贡献，但后续 token 仍条件于旧前缀，因此不会恢复完整的 on-policy 轨迹分布，也会减少每个生成 token 对应的学习信号。

自定义 agent hook 需要正确保留续跑 tokens、masks 和 metadata，并实现兼容的 abort 行为。保存工具调用的文本，不代表外部工具的副作用自动可以恢复。具体见[标准 sampler](https://github.com/THUDM/slime/blob/main/slime/rollout/sglang_rollout.py)与 [hook 契约](../get_started/customization.md)。

(distributed)=
## 从本地持续队列到分布式 producers

两条异步路径都使用 `slime.rollout.fully_async_rollout.generate_rollout_fully_async`。默认 object-store 数据源选择管理进程内的后台 worker；选择 straw 后数据源提供 queue readers，转而使用 `DistributedRollout`。每个存活且具备 CPU 资源的 Ray 节点获得一个生成 actor。这些 CPU producers 向 SGLang 发请求，并不是额外的模型副本。

```{mermaid}
flowchart LR
    Q[straw prompt / partial tasks] --> W0[节点 0 producer]
    Q --> W1[节点 1 producer]
    Q --> WN[节点 N producer]
    W0 --> S[SGLang GPU engines]
    W1 --> S
    WN --> S
    S --> R[持久化完整组与张量]
    R --> B[全局 batch collector]
    B --> T[Megatron]
    T -->|权重与任务接收协调| S
```

快 worker 可以组成下一批，不必等待每个 worker 都完成。已完成结果的预取量有限，训练慢时通过 backpressure 控制生成。权重更新时暂停接收新任务、保存结果，再恢复。Aborted 组回到队列，不会当作完整训练数据。存储与续跑仍是独立概念：同步的 partial flag 控制 batch 边界上保存未完成任务；异步 worker 自己处理 aborted 组。

设 $C$ 为 `sglang_server_concurrency`，$E$ 为逻辑 rollout 引擎数，$G$ 为每 prompt 回复数，$W$ 为符合条件的 worker 节点数。分布式实现把

$$K=\left\lfloor\frac{CE}{G}\right\rfloor$$

个组槽位按商和余数分给各 worker。每个 worker 至少得到一组，因此要求 $CE\ge WG$。这是并发预算，不是吞吐；引擎延迟、工具、奖励计算与存储都会影响速度。引擎计数以 slime serving 配置为准，包括 PD 分组，不能用 GPU 数直接替代。见 [worker 选择](https://github.com/THUDM/slime/blob/main/slime/rollout/fully_async_rollout.py)和[分布式调度](https://github.com/THUDM/slime/blob/main/slime/rollout/fully_async_distributed.py)。

## 样本过期与吞吐

默认只记录陈旧度。内存队列和 Straw 都可以在 fully async 模式下启用上限。例如，以下配置允许组内最老的生成 token 落后两次权重发布。

```bash
--rollout-function-path slime.rollout.fully_async_rollout.generate_rollout_fully_async \
--max-rollout-staleness 2 \
--max-stale-rollout-groups 128
```

每次 learner 同步成功后，管理器读取 serving 中可更新模型的实际版本 $v$，入批前再次核对。组年龄等于 $v$ 减去所有候选、所有片段的 `weight_versions` 最小值。单次 SGLang 请求跨版本时也计入每段版本。若当前版本为 11，组内版本为 9、10、11，年龄为 2，上限为 2 时可以入批。若包含版本 8，整组会在动态过滤之前被拒绝。上限为 0 时只接受当前版本的生成结果。

- 默认 `--stale-rollout-action requeue` 从原 prompt 重新生成整组，清除旧生成结果、奖励和路由记录。`--stale-rollout-action drop` 直接丢弃整组。
- 默认每次发布后检查在途组。一旦观察到超限 token，就取消该组并按上述策略处理。内置 SGLang 路径通过稀疏流式响应获取进度，按请求 ID 取消。自定义生成器可在每轮更新输入样本的 `weight_versions`，或调用 `slime.utils.http_utils.current_generation.get().observe(version, new_token_count)` 报告进度。先确认 `get()` 返回非空。仅在结束时返回版本的生成器只能在版本可见后检查。
- `--no-stale-rollout-early-abort` 关闭在途取消。已超限的 partial 仍然不能续写。等待首个 token 的空 prompt 可以继续排队。
- `--max-stale-rollout-groups` 默认为 `max(64, 8 * rollout_batch_size)`，按批次累计，超过时停止补采并报错。陈旧拒绝独立于服务故障和动态过滤预算。
- 开启上限后，版本必须是非负整数。未知版本、未来版本、serving 实例版本不一致或恢复时版本回退都会报错。Straw 保留发布版本及原始输入引用，恢复的候选仍须重新检查。若训练故障恢复要求原样重放已经提交的训练批次，而该批次已超限，请从联合 checkpoint 恢复并重采。

W&B 的 `rollout/staleness/` 下保留 `mean`、`max` 和 `unknown_count`。启用上限时额外记录以下指标。

| 指标 | 含义 |
| --- | --- |
| `accepted_age_0`、`accepted_age_1`、`accepted_age_2`、`accepted_age_3_plus` | 最终入批的 Sample 数，按每个 Sample 自身最老版本分桶。多片段轨迹按片段统计 |
| `rejected_groups`、`rejected_ratio` | 陈旧拒绝组数及其占本批已处理组数的比例，包含提前取消和过期续写 |
| `discarded_tokens` | 已观察到的被丢弃生成 token 数，跳过工具返回等环境内容 |
| `early_abort_groups`、`estimated_saved_tokens` | 提前取消的组数和这些组内未完成候选的剩余生成预算估计。稀疏进度可能漏掉最后一帧之后的 token，实际续写也可能提前 EOS |

若 producer 每秒稳定产出 $\lambda$ 个被接受的组，训练每秒消费 $\mu$ 个，吞吐上限为 $\min(\lambda,\mu)$。当 $\lambda>\mu$，无限队列约以 $\lambda-\mu$ 的速度增长，需要 backpressure。稳定队列按 Little 定律有 $L=\lambda W_q$，其中 $L$ 是平均排队组数、$W_q$ 是平均队内时间。只有其他环节吃得下，增加 producer 才有用。

同时观察 `staleness/mean`、`staleness/max`、有效组吞吐、reward、mask/clip 比例及训推 log-prob 差异。Off-policy 修正不保证任意延迟都无害。[系统耗时推导](rl-systems.md#async)与 [PipelineRL 论文](https://arxiv.org/abs/2509.19128)可作为流水线背景，实际行为以上述 slime 实现为准。

## straw 持久化与恢复

实验室要求填写共享 JuiceFS 目录、run ID 和部署声明，并导出：

```bash
--rollout-data-transport straw \
--rollout-data-dir /shared/juicefs/jobs/my-run/rollout_data \
--rollout-queue-run-id my-run \
--rollout-storage-profile juicefs \
--rollout-storage-declaration /shared/juicefs/deployment.json
```

各节点安装同版本 `straw-queue`，将经过验证的存储挂载到相同绝对路径。声明文件记录挂载和 durability 属性，不负责创建挂载。straw 保存 prompt tasks、partial/ready 组、训练 batch 与打包张量；租约使失联 worker 的未完成工作可再次被领取。R3 与 SC 张量记录可以在阶段间复用，不必复制字节。

straw 短配方每轮保存。整任务恢复时，加载指定的**模型/优化器 checkpoint**，并从保存的输入重新 rollout。Rollout 状态缺失或不可读时会打印 warning，回退到可读的 dataset 游标；游标也不可用时从数据集开头读。它不恢复 GPU KV cache，也不保证后续随机生成完全相同。数据集、tokenizer、run ID 和存储设置需与 checkpoint 兼容。整任务重启前停止上一任务，coordinator 不会自动 failover；保留 serving 的恢复见[故障容错](fault-tolerance.md)。完整设置、leases、GC、回退行为见 [straw 指南](straw.md)及[文件系统契约](https://github.com/zhuzilin/straw/blob/main/docs/FILESYSTEM.md)。

连续异步路径不支持内联评估与 `--rollout-all-samples-process-path`，请独立评估。straw 不支持 `--buffer-filter-path`，采用自己的持久排序。Replay 见[调试](../developer_guide/debug.md)，改变并发前先做 [profiling](../developer_guide/profiling.md)。
