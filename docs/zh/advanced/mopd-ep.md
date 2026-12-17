# MoE 全词表 MOPD 的专家并行

先按[运行说明](full-vocab-mopd.md)准备独立的 learner、rollout 和冻结教师资源池。环境与 FA2 设置见[本机验证记录](mopd-0.4.md)。下文命令从仓库根目录运行。先固定轨迹做回放，再测在线吞吐。

## 选择并行度

训练和教师都使用 BF16，PP 和 CP 固定为 1。Megatron 在同一组 GPU 上分别组织注意力和专家。总卡数必须同时是 TP 和 `EP × ETP` 的整数倍。每层的路由专家数也需要能被 EP 整除。TP 和 EP 都大于 1 时，脚本自动开启 sequence parallel。下表使用默认的 `head_parallel_size: 1`，词表按 TP 切分。

| 配置 | 注意力 DP | 每卡路由专家数，按每层 256 个计算 | 每张卡缓存单个冻结输出层的大小 |
| --- | ---: | ---: | ---: |
| 8 卡，TP=1，EP=8，ETP=1 | 8 | 32 | 970 MiB |
| 8 卡，TP=2，EP=8，ETP=1 | 4 | 32 | 485 MiB |
| 8 卡，TP=4，EP=8，ETP=1 | 2 | 32 | 242.5 MiB |

大小按词表 248320、隐藏维度 2048 和 BF16 计算。TP=2 时缓存 7 个输出层合计约 3.32 GiB/卡。提高 TP 能减少每卡词表存储，也会增加 TP 归约。多节点上先让每个 EP 组落在同一高速互联域，检查实际 rank 放置。

## 在 DP 组内切分词表

当学生 TP=1、EP=8 且一个节点有 8 张 learner 卡时，可在已有 YAML 中调整以下字段。同步 R3 继续使用 `--use-rollout-routing-replay`。

```yaml
opd:
  head_parallel_size: 8
  ep_share_heads: true
  fused_backward: true
  chunk_tokens: 512
```

`head_parallel_size` 默认 1。设置为 \(g>1\) 时，要求学生 TP=1，\(g\) 整除注意力 DP 大小，且每个节点都能组成完整的 head 组。启动时按 Linux 内核 boot ID 识别同节点进程，并检查每个组都包含在学生输出权重实际使用的 Megatron DDP 归约组中。组内各 rank 的微批次数和各 optimizer step 的边界必须一致。调整 \(g\) 不改变学生权重格式、教师身份或采样指纹。

每个 rank 下载 \(C=\lceil V/g\rceil\) 行教师 head，起点为组内编号乘以 \(C\)，无效尾列不进入 KL。按教师 ID 排序处理整个组的教师并集。某张卡没有对应样本时，仍以零行参与。对同一词表分片的多个副本，`ep_share_heads` 可跨组共享下载。按 BF16 和 \(V=248320, H_T=8192\) 计算，每个教师每卡缓存从 3880 MiB 降至 485 MiB。学生输出层和 `main_grad` 沿用原有 DP 布局，支持输入输出权重绑定。

对每位教师，先交换各卡监督行数，再将学生 hidden、教师 hidden 和前向求梯度所需的行权重补齐到组内最大行数并 all-gather。去除行填充后，每张卡计算全组相同数量的行和自己的词表分片，按块归约最大值和矩。各卡只返回本地 KL，学生 hidden 的梯度经 FP32 reduce-scatter 回到原卡，随后转换为 BF16。开启前向求梯度时，反向仍在本地检查实际 upstream，使用 Megatron 原参数的 hook。关闭时反向再收集实际 upstream 并重算投影。

设 \(J_p\) 是一个 head 组 \(G\) 内第 \(p\) 张卡的词表区间，\(H_r\) 为第 \(r\) 张卡的学生监督行，\(D_r\) 为已乘原损失行权重的学生 logits 梯度。该卡只执行

\[
\Delta W[J_p] = \sum_{r\in G}D_r[:,J_p]^\mathsf{T} H_r .
\]

对任一词表列，每个组恰有一张卡写入该组全部样本的贡献。Megatron 的参数 DP 归约将各组贡献相加，得到全 DP 的梯度，保留原有平均或缩放系数，无需额外乘除 \(g\)。绑定权重时输入 embedding 的梯度仍按本地样本累加。

### 显存与指标

- 词表工作区随 `chunk_tokens × C` 变化。按 \(g\) 倍增大块长可以在近似相同的词表工作区预算下减少归约次数。全组 hidden、补齐缓冲和梯度归约缓冲另占显存，监督行不均衡时应检查实际峰值。
- `perf/opd_head_rank_<全局编号>_rows_mean` 统计该卡每微批的原始监督行数。`perf/opd_head_group_max_rows_mean` 和 `perf/opd_head_group_rows_mean` 分别统计组内最大值和总和。教师各自补齐，混合教师时通信行数可高于微批总行数。
- `perf/opd_head_all_gather_s` 和 `perf/opd_head_reduce_scatter_s` 包含补齐和拆包。对应的 `_bytes` 为所有卡发送给同伴的逻辑字节总和，计入行填充并排除本地复制。`perf/opd_kl_tp_reduce_s` 记录行统计量归约。
- `perf/opd_head_loss_rank_mean_s` 为各卡前后向合计的均值，`perf/opd_head_loss_s` 和 `perf/opd_head_loss_rank_max_s` 取合计耗时最慢的卡。各阶段独立最大值可能落在不同卡上。比较时还需查看 `perf/opd_learner_compute_s` 和 `perf/opd_peak_allocated_gib`。

### 8 卡 R3 对照

8 张与 vLLM 共享的 A100-SXM4-80GB，TP=1、EP=8，每个 Ray actor 只看见自己分配的 GPU。用 `run-opd-replay.sh full --use-rollout-routing-replay` 回放同一组 20 批固定轨迹，去掉前两批后取均值。学生为单层 Qwen3 MoE，8 个专家、top-2，宽度 128，词表 16384。宽度 1024 的冻结教师由本机 HTTP 服务返回提前计算的 hidden。三组 NCCL 通道上限均为 8，缓冲区 4 MiB。

每批 64 条轨迹、18432 个监督 token，每卡两个微批。每微批各卡原有监督行数的均值为 1152，组内最大值的均值为 1888。分片后每卡均计算全组平均 9216 行、每行 2048 个词表列。各批次的 `workload_hash` 和有效 token 数匹配，逐批 KL 均值与基线的最大绝对差为 \(1.18\times10^{-7}\)。

| 指标 | g=1，块长 512 | g=8，块长 512 | g=8，块长 4096 |
| --- | ---: | ---: | ---: |
| 每卡冻结 head | 32 MiB | 4 MiB | 4 MiB |
| 每卡词表工作区 | 32 MiB | 4 MiB | 32 MiB |
| 稳态单卡峰值 allocated | 0.15086 GiB | 0.15329 GiB | 0.18230 GiB |
| head 前向最大耗时 | 6.85 ms | 723.95 ms | 156.91 ms |
| head 反向最大耗时 | 3.10 ms | 0.77 ms | 0.62 ms |
| head 合计卡间均值 | 4.29 ms | 720.89 ms | 153.64 ms |
| head 合计最慢卡 | 8.54 ms | 724.35 ms | 157.36 ms |
| learner compute | 656.12 ms | 1334.30 ms | 804.32 ms |

在这组小模型回放中，分片节约的缓存被额外的 hidden 和通信缓冲抵消。块长 512 时，行统计量归约、all-gather 和 reduce-scatter 分别占用 656.58、57.82 和 11.53 ms。增大到 4096 后行统计量归约降至 91.55 ms，总计算时间仍比基线增加 22.59%。不同 NCCL 设置对数值影响很大，单通道、256 KiB 缓冲的独立对照中，块长 512 的 learner compute 从 932.30 增至 2074.54 ms。

另做 8 卡独立 head 对照，学生宽度 2048、教师宽度 8192。每卡可用显存仅约 4 GiB，词表缩至 49152，各卡监督行数依次为 64 到 512，步长 64。块长 512，预热 3 次后测 10 次。g 从 1 调到 8 时，教师缓存从 768 降至 96 MiB，词表工作区从 96 降至 12 MiB，峰值 allocated 从 1.616 降至 0.990 GiB，最慢卡前后向耗时从 5.97 增至 43.21 ms。独立测量排除了外层统一执行的学生 DP 梯度归约。

需要释放教师缓存时可试用分片，并根据显存余量增加块长。吞吐优先时先保留默认值，在实际集群上用相同轨迹比较。共享卡的小模型结果无法预测独占卡上 248320 词表的端到端速度。

## 训练与回放

本机 Qwen3.6-35B-A3B 与下面的 Qwen3.5 MoE 预设通过了配置校验。8 张 80 GiB 卡上全参数 Adam 的显存预算很紧，示例将优化器状态卸载到 CPU，需预留足够的主机内存和传输带宽。这里未验证 35B 的显存峰值和端到端吞吐。先限制实际样本长度，`PACKED_TOKENS` 是拼批预算，超长的单条轨迹仍可能独占一个更大的微批次。

```bash
export MODEL_PRESET=scripts/models/qwen3.5-35B-A3B.sh
export HF_CHECKPOINT=/mnt/nfs_shared/models/Qwen3.6-35B-A3B
export STUDENT_CHECKPOINT=${HF_CHECKPOINT}_torch_dist
export LEARNER_TP=2 LEARNER_EP=8 LEARNER_ETP=1 PACKED_TOKENS=2048
export MOPD_DISPATCHER=alltoall
offload=(--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer)
```

将 `OPD_CONFIG` 指向实际教师注册表，设置 `PROMPT_DATA`、`REPLAY_DATA` 和 `OPD_BENCHMARK_TEACHER_ID`。使用与录制时相同的 `GLOBAL_BATCH`，并设置相应的 `NUM_ROLLOUT`。下面的两次运行共用初始权重、轨迹、教师和优化器配置，分别保存指标。若首轮显存不足或余量很小，先减小真实序列长度或增加训练资源。

```bash
export LEARNER_GPUS=8 OPD_METRICS_INTERVAL=1 OPD_BENCHMARK_ID=qwen36-35b-ep8
SAVE_DIR=/tmp/mopd-ep8-full MOPD_RECOMPUTE=full \
  bash examples/on_policy_distillation/run-opd-replay.sh full "${offload[@]}"
SAVE_DIR=/tmp/mopd-ep8-selective MOPD_RECOMPUTE=selective \
  bash examples/on_policy_distillation/run-opd-replay.sh full "${offload[@]}"
```

回放使用单节点 learner。在线训练改用 `LEARNER_NODES` 和 `LEARNER_GPUS_PER_NODE`。设置新的 `SAVE_DIR` 后，下面的例子另外分配 8 张卡给一个 SGLang 引擎。教师使用独立资源。`ROLLOUT_EP` 只控制 SGLang，默认 1。

```bash
LEARNER_NODES=1 LEARNER_GPUS_PER_NODE=8 ROLLOUT_GPUS=8 ROLLOUT_TP=8 ROLLOUT_EP=8 \
  MOPD_RECOMPUTE=full bash examples/on_policy_distillation/run-full-vocab.sh --use-rollout-routing-replay "${offload[@]}"
```

上面的同步示例使用 R3，要求 `opd.prefetch_rollouts: false`。SGLang 返回学生实际选择的全局专家编号，训练端按打包顺序和 SP 分片对齐。教师 EP 与学生 EP 各自独立。回放时需要保留生成端的专家编号，具体见[同步路由重放](full-vocab-mopd.md#同步-moe-学生的路由重放)。

- `MOPD_RECOMPUTE=full` 保留原有整层重计算，显存紧张时先用它。`selective` 使用 Megatron 的 `moe_act`，需支持该选项的 grouped GEMM 专家，能避免因整层重算而重复的 token 分发和合并。`none` 关闭脚本配置的重计算。
- `MOPD_DISPATCHER=preset` 沿用模型预设。上述预设使用 `alltoall`。训练、回放和教师进程都能单独选择 `alltoall` 或 `deepep`。后者使用 Megatron flex dispatcher，需要与硬件和环境匹配的 DeepEP。切换时保留相同的重计算模式。

### 教师服务

在教师节点单独设置匹配教师权重的 `MODEL_PRESET`、`HF_CHECKPOINT`、`TEACHER_CHECKPOINT`、`TEACHER_ID`、`TEACHER_VERSION`。教师和学生可以有不同的并行度。示例启动一个 4 卡副本。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 TEACHER_TP=1 TEACHER_EP=4 TEACHER_ETP=1 \
  TEACHER_BATCH_TOKENS=4096 TEACHER_BATCH_WAIT_MS=2 \
  bash examples/on_policy_distillation/serve-hidden.sh
```

- `TEACHER_GPUS` 默认取 TP 和 `EP × ETP` 的最小公倍数。EP=1 时一个副本占用 TP 张卡。教师 EP 要求无容量丢弃、无强制随机负载均衡，保证缓存的目标不随同批请求发生变化。
- 每个注意力 DP 组内的不同 rank 处理独立输入。同一 TP 组拿到相同请求。示例有 4 路，每路最多拼 4096 个输入 token，超出预算的单条请求独占一路。预算设为 0 时每路只跑一条。队列较空时可用 `TEACHER_BATCH_WAIT_MS` 设置有限等待，默认 0。空闲路用短占位序列参与专家通信，返回时只收集真实请求的预测位置。
- 查看 `/info` 中的 TP、EP 和 DP。用 `/loads` 中 `counters.active_lanes / counters.total_lanes` 观察各路利用率。若多次出现空闲且排队很短，先增加同时在途的请求，再考虑延长等待。
- 服务端将输出层保存在 CPU 上供下载。独立输出层的 GPU 权重在启动后释放，与输入嵌入共享的权重保留。

## 训练端调优

[示例 YAML](../../../examples/on_policy_distillation/full-vocab.yaml) 中的 `opd.hidden_prefetch` 默认开启，稠密模型和 MoE 都能按整批预取。并发、内存预算和不同教师宽度的设置见[全词表 MOPD](full-vocab-mopd.md)。开启 head 并行时，稠密模型也能在相同分片的副本之间使用 `ep_share_heads`。

| 选项 | 默认 | 适用情况 |
| --- | --- | --- |
| `ep_share_heads` | 开 | DP 大于 1 时，首次使用的教师每个 TP 分片只下载一次，再广播给同分片的 DP 同伴。按各教师的实际宽度检查累计缓存需求，容量不足时切换至各卡按需 LRU。每卡仍保留自己的副本。 |
| `ep_align_microbatches` | 关 | 同一步内各 rank 按已有微批次的输入 token 数降序对齐。保留样本归属、拼批边界和每次更新所含的轨迹。累加顺序变化可能产生浮点差异。 |

检查 `opd_metrics.jsonl` 的稳态记录，用同一组 `opd/workload_hash` 和相同有效 token 数对照。用有效 token 总数除以总秒数衡量吞吐。重点查看 `perf/opd_target_wait_s`、`perf/opd_peak_allocated_gib`、`perf/opd_head_download_bytes` 和 `perf/opd_head_dp_received_bytes`。后两项分别表示 HTTP 传入字节和 DP 广播接收字节。

在 `--opd-metrics-interval` 指定的采样批次，额外记录两项均衡度。对每组同一时刻的调用，分子累加各卡的行数，分母累加该组最大行数乘以组大小，最后相除。越接近 1 越均衡。

- `perf/opd_ep_input_balance` 统计各微批次逻辑输入 token 数。偏低时先测长度对齐。
- `perf/opd_ep_routed_balance` 统计各 MoE 层路由后送给本卡专家模块的行数，包含重计算和实际填充。若输入已均衡但这项偏低，检查专家路由分布和 EP 放置。该值只反映卡间负载，不能衡量单卡内不同专家的差异。

## 整批预取的 R3 回放

两张共享 A100 上运行 `run-opd-replay.sh full --use-rollout-routing-replay`。单层 Qwen3 MoE 测试模型，宽度 128，词表 16384，4 个专家、top-2，EP=2、TP=1，TileLang 分块 512。全局批量 64，每卡 6 个微批。教师在本机 HTTP 服务中返回提前计算的真实 BF16 hidden，延迟实验给每个 GET result 额外加 80 ms。每组 20 批的 `workload_hash`、有效 token 数和逐批 KL 均匹配，去掉前两批后计算平均耗时。

| 场景 | 预取 | learner | 目标等待 | 主机峰值 PSS | 单卡峰值 allocated |
| --- | --- | ---: | ---: | ---: | ---: |
| 已就绪 | 关 | 915.95 ms | 125.55 ms | 4.934 GiB | 0.13884 GiB |
| 已就绪 | 开 | 782.82 ms | 0.07 ms | 4.993 GiB | 0.13957 GiB |
| 加 80 ms | 关 | 3767.38 ms | 2918.66 ms | 4.894 GiB | 0.13884 GiB |
| 加 80 ms | 开 | 1317.87 ms | 407.04 ms | 4.994 GiB | 0.13957 GiB |

主机峰值为整个任务中两个 learner 及其预取进程的 PSS 采样总和的最大值，采样间隔约 250 ms。显存采用稳态各批 `perf/opd_peak_allocated_gib` 最大值。开启预取后每个组长的注册内存峰值为 4.25 MiB，队列最深 32 条。测量范围覆盖真实训练和 HTTP 拉取，生产教师的实时推理、跨节点网络以及大模型的内存占用需单独评估。

全局批量 8、每卡 2 个微批时，三轮就绪对照的平均目标等待从 14.01 降至 0.16 ms，learner 从 581.85 变为 584.28 ms，慢了 0.42%。其中梯度收尾均值从 477.38 变为 488.17 ms。首轮使用异步逐条释放，后续两轮使用异步分批释放。小批量尚未满足每轮都不变慢的要求。加 80 ms 延迟时，目标等待从 344.76 降至 77.79 ms，learner 从 932.39 降至 627.06 ms。

## 两张共享 A100 上的测量

两层 BF16 GPT，隐藏维度 256，8 个路由专家、top-2，EP=2、ETP=TP=1，词表 32768。每卡 4 个微批次，序列长度 256 或 2048，响应占一半，TileLang 分块 256。固定权重和目标，预热后交替顺序测 8 轮，计时包含前后向和 DDP 梯度同步，每轮取最慢 rank。计时不含优化器、真实教师服务、rollout 和权重发布。

| 重计算，含门控共享专家与 permute fusion | 中位耗时 | 每卡 all-to-all 调用 | 每卡 API 输入量 | 额外显存峰值 |
| --- | ---: | ---: | ---: | ---: |
| 整层 | 252.49 ms | 72 | 54.33 MiB | 35.66 MiB |
| 仅专家激活 | 177.22 ms | 48 | 36.22 MiB | 54.08 MiB |
| 仅专家激活，额外开启共享专家重叠 | 186.46 ms | 48 | 36.22 MiB | 53.08 MiB |

本组中仅重算专家激活使前后向耗时下降 29.8%，代价是额外显存峰值增加约 18.4 MiB。三组 KL 汇总相同。通信计数来自单独一轮的 `torch.distributed.all_to_all_single` 调用，API 输入量包含发往本卡的数据。显存取预热后相对步前 PyTorch 已分配量的最大增量，不包含常驻模型和通信库分配。

另做了两组独立实验，不能跨组比较绝对时间。

- 去掉共享专家、重计算和 permute fusion 后，长度对齐前后为 204.13 和 203.97 ms。历史实验使用已移除的单线程、单微批预取，模拟每条目标等待 8 ms 时耗时从 265.23 降至 244.34 ms，目标立即就绪时升至 226.83 ms。
- 保留共享专家和选择性重计算，将词表缩至 8192，最长输入缩至 1024，限制 NCCL 缓冲以适应共享卡的剩余显存。all-to-all 为 193.53 ms，DeepEP 为 310.95 ms。此结果只覆盖这组小输入和本机通信设置，跨节点或大模型需独立测试。

两卡和四卡测试覆盖真实 Megatron MoE 主干、词表切分、损失及专家梯度对照。教师测试另启独立进程，与 Hugging Face 模型对照 logits。本地原始脚本和结果保留在 `local/verification-mopd/ep/`，不随 Git 分发。复测正确性可运行以下命令。

```bash
python -m pytest -q tests/test_opd_ep.py tests/test_opd_teacher_server.py \
  tests/test_opd_metrics.py tests/test_opd_runtime.py tests/test_dp_schedule.py
```
