# 长序列策略训练、调度与恢复

以下开关各自默认关闭。部署时先在少量样本上核对实际 K、优化器步数和学习率。

## 同步 RL 的断点恢复

启用 `--sync-policy-binding` 后，普通同步断点和 Straw 联合断点都会写入第 2 版 `sync_configuration`。恢复前检查模型与数据来源、采样、损失、奖励归一化、优化器和学习率计划等配置。自定义 YAML 在校验前生效。未指定 `--eps-clip-high` 时按 `--eps-clip` 的实际值比较。可读取的本地 prompt 文件按内容校验，包含行切片的数据路径也会校验原文件。插件源码、远端服务行为和模型目录内容仍需在部署时固定，配置检查本身无法保证逐位复现。

* **精确续训**沿用原有训练配置。可以更改日志目录、发布位置和本次截止点 `--attempt-end-step`。如需提前结束，保留原有的 `--num-rollout` 学习率计划。
* **主动调整策略**时显式列出允许变更的字段。例如 `--rollout-temperature 0.8 --sync-resume-allow-changes rollout_temperature`。如果上下裁剪界一起变化，需列出 `eps_clip eps_clip_high`。允许项还包括 `eps_clip_c`、`value_clip`、`clip_grad`、`rollout_top_p`、`rollout_top_k`、`rewards_normalization`、`grpo_std_normalization`、`normalize_advantages`、`entropy_coef`、`kl_loss_coef`、`tis_clip`、`tis_clip_low`。建议使用新的保存目录和实验名。日志及后续断点的 `sync_resume_exception` 记录实际变化。该选项无法放宽输入、模板、优化器、文件和版本校验。
* **旧版同步断点**没有记录部分策略参数。核对原启动命令后，用 `--allow-legacy-sync-checkpoint` 显式迁移一次，仍需通过旧字段及完整性校验。下次保存写入新版配置。迁移和策略调整分开执行。首个断点之前若从 Straw 的预写日志恢复，必须有相同的同步配置，不能对已经生成的批次变更策略。

以上选项针对通用同步 RL。全词表 MOPD 继续使用独立的 OPD 配置校验。

## 调试回放与多段轨迹指标

`--load-debug-rollout-data-subsample r` 对 `.pt` 和 `.straw.json` 使用相同规则。传入归档原有的 `--rollout-batch-size` 和 `--n-samples-per-prompt`。比例范围为 `0 < r ≤ 1`，选取 `max(1, floor(原题组数 × r))` 个完整题组，按首次出现顺序从两端取，奇数时开头多取一组。保留入选题组的所有尝试、片段及原始顺序。优先使用 `group_index`，其次使用元数据 `slot`。没有两者的旧归档要求每题连续出现 K 次尝试，按 `rollout_id` 或 `index` 识别同一次尝试。

批次校验和按步数推算的 global batch 使用抽样后的题组数。原本一轮一步的整批配置也会等比例缩小。独立指定的小批次仍遵守整除、短步和 DP 对齐约束。抽样不能修复源数据本身缺失的片段。

| 统计单位 | 主要指标 | 计算方式 |
|---|---|---|
| 尝试 | `rollout/attempt/count`、`error_cat/*`、`response_len/*`、`repetition_frac` | 每条轨迹权重相同。长度取已记录的整条输出长度或累计有效响应长度，任一段重复即计一次。评估已折叠的结果每次调用计一次 |
| 尝试 | `rollout/staleness/*` | 取各段最旧版本，任一段历史缺失或无效时整次记为未知 |
| 实际参与训练的尝试 | `rollout/raw_reward`、`rewards`、`truncated`、`response_lengths` | 跨 DP 切分前按实际调度汇总。奖励取一次，任一段截断即计一次，响应长度累加原始段长 |
| 物理训练段 | `rollout/segment/count`、`rollout/segment/response_len/*` | 每段各计一次。多段批次另保留 `segment/error_cat/*`、`segment/staleness/*` 以及奖励、截断和原始长度的段均值 |
| Token | `rollout/tokens/response`、`supervised`、`supervised_fraction` | 统计响应总量、掩码有效的监督量及其比值。请求吞吐和缓存统计继续按实际请求及 token 计算 |

## 分块策略头

`--policy-head-chunk-tokens 256` 在 LM head 投影前逐段取出响应对应的前一位置。前向仅保留所选 token 的 logprob 和监控用的熵。反向逐块重新投影，按实际上游梯度计算 hidden 梯度，并直接累加 FP32 main_grad。共享 embedding 保留输入侧的梯度。分块峰值随块大小和有效词表大小变化。

适用于无偏置文本 head、TP=PP=CP=1 的 GRPO/GSPO，要求 `--use-rollout-logprobs --entropy-coef 0 --kl-coef 0 --rollout-top-p 1`，不支持额外 KL loss、MTP、OPD、score centering、FP8、TIS 和 OPSM。词表用 `vocab_size` 截断，排除 Megatron 补齐列。监督目标越界直接报错。若旧 head 将补齐列纳入过归一化，需以有效词表参考值检查差异。长 prompt、短 response 收益通常更大，全响应场景应另测反向重算成本。

## 资源与批次

* `--actor-node-gpus <IP1>=2,<IP2>=1` 以指定顺序为每个 Ray 节点分配 learner rank，节点内按实测 GPU ID 排序。命令行中的 IP 必须是 Ray 注册地址。该项覆盖均匀节点参数，不能与独立 OPD 放置配置或 critic 同用。共卡仅支持单一同构引擎布局，要求所有 learner 卡都被覆盖、每个引擎在一台机器上占用连续卡。训练进程用 CUDA UUID 建立 NVML 亲和性。
* `--use-dynamic-batch-size --max-tokens-per-gpu 8192 --allow-short-rollout-step` 保留不足一整步的尾部。完整轨迹及其所有训练段在同一优化器步，必要时从前一步移动整条轨迹，使各 DP rank 都有物理段。仍无法满足对齐、超出 token 上限时失败。禁止同时启用丢尾。显式给出 `--global-batch-size` 可以避免用每轮步数反推非整数批大小。实际轨迹数决定默认 loss 分母和 scheduler 增量。启用按 token 归一化时沿用该模式的 loss 分母。
* `--quarantine-failed-attempts` 另需 `--allow-partial-rollout-groups --sync-policy-binding` 及上述短步配置。仅支持同步 GRPO/GSPO、object-store、内置同步采集、逐样本判分。一个片段出现故障即隔离整个抽号。正常截断、零分不会因此移除。剩余至少两次完整尝试才进入动态过滤器，否则整组按现有补采预算替换。每题按有效尝试归一化，pass@k 另报覆盖率。接收凭据记录原题位、抽号、片段数、原因、替换组与实际 K，保存在样本元数据及 `rollout/admission_<id>.json`。不自动重试工具动作。监测故障与任务难度的相关性，避免引入样本选择偏差。

## 直接分池、流式截断和静态题竞速

`--sync-policy-binding --rollout-length-pools --rollout-pool-reserve-tokens 32` 使用已确认发布的学生端点。每轮从 `/server_info`、`/v1/loads` 读取上下文、KV 容量和并发上限。按真实 prompt ID 数、剩余生成预算及保留量申请本地槽位，优先匹配较短上下文，容量不足时等待。仅用于此采集器独占的单调度器引擎，无法计入其他客户端占用。工具适配器可通过 `slime.utils.http_utils.post` 向学生路由地址发送标准单条 token-ID 请求。要求全词表采样 logprob，暂不支持 R3、OPD、score centering 或异步跨版本生成。已有 fully async 继续使用独立的陈旧度上限。

* `--rollout-repeat-count N --rollout-repeat-period P` 检测最长 P 个 token 的连续重复块，N 至少为 2。按原始 ID 跨 SSE 帧跟踪，每个请求独立计数。终止帧优先，提前截断保留已接收帧，按请求 ID 通知目标引擎。训练视作截断，原始原因保留为 `repetition`。代码、表格等任务有误截风险。
* 仅对无副作用的内置静态生成，可显式组合 `--allow-static-rollout-race --rollout-backup-delay-s 5`。原请求到时仍未完成且同上下文池有余量时只加一个同预算候选。先完成的有效回复胜出，判分在选定后进行。该选项改变长度和采样分布。额外 token 指标 `rollout/pool/discarded_observed_tokens` 只统计已收到的流帧，取消时尚未传出的生成量不在其中。

## 截止、逐次更新日志和发布

`--num-rollout 100 --attempt-end-step 20 --save /local/job --save-interval 10` 保持 100 轮的学习率计划，本次截止到 rollout 19（从 0 计数），末轮强制同步保存。恢复时移除截止参数或提高到新的独占上界。MOPD 到达边界时不会预取下一轮。

`--update-metrics-dir /logs/job` 从首轮开启，用于 PP=1 的 actor 更新。driver 每轮原子落一个 JSON，记录每次 optimizer 尝试的实际 LR 列表、采样版本、样本时钟、loss 和耗时。只有成功更新推进编号，跳过的尝试留在本地记录。W&B 或 TensorBoard 每个成功更新写一次，整轮汇总放在该轮最后一次成功更新。评估及独立 OPD 诊断仍单独记。恢复需保留 `rollout/updates_<id>.json`。同编号相同记录不会重复发送，冲突时应为新实验选新目录。本地记录先落盘，远端跟踪器异常时可能少报，JSON 为审计依据。

`--checkpoint-publish-dir /nfs/job --checkpoint-publish-interval 20` 将本地保存和后台发布分开。发布间隔应为保存间隔的正整数倍，省略时每次保存都发布。末次保存始终发布。限定单节点 learner 和 object-store，driver、数据源与 trainer 必须能访问相同的本地保存目录。下一次保存及退出前等待在途发布，失败会报错并保留本地文件。发布器核对分片、游标、跟踪文件及 SHA-256，暂存目录完成后重命名并更新 `latest.json`。恢复时将 `--load` 指向其中的 `step_XXXXXXX` 目录。已发布目录禁止覆盖，使用独立的实验目录，按存储策略另行保留或回收历史版本。
