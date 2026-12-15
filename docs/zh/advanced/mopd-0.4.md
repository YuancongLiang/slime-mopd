# Slime 0.4 迁移与 MOPD 性能验证

本次迁移以新仓库的 `8ec3d9ed` 为起点，包含 `v0.4.0` 之后的 35 个提交。合并提交 `2ba71e60` 保留了旧仓库至 `e37caf32` 的 7 个定制提交，也纳入了当时工作区的 coding-agent 适配。该合并点保留旧版 KL 实现，可用作性能基线。

## 训练入口与兼容性

- 全词表蒸馏使用 [train_mopd.py](../../../train_mopd.py)。也可以通过 `train.py` 指定 `--use-opd --opd-objective full_vocab_reverse_kl --opd-config ...`。两个入口共用 0.4 的创建、恢复、退出流程。具体配置与限制见[全词表运行说明](full-vocab-mopd.md)。
- `BatchBuilder` 负责转换和 DP 划分。每个片段的教师目标、领域、策略版本随 tokens 一起分片。混合批次可以同时含单条轨迹和多片段轨迹，损失按完整 rollout 的有效 token 数归一化。
- 普通数据源把领域采样状态随检查点保存。Straw 队列保留数据集和采样配置标识，按已抽取次数重建加权采样游标。发生恢复时需要重放采样，代价随已抽取次数增长。检查点边界暂停预取，联合检查点包含策略版本与教师 head 哈希。
- [Coding Agent 示例](../../../examples/coding_agent_rl/README.md)保留 0.4 的异步入口。此次迁入的同步脚本包括 2B、27B、35B 的单机入口，支持按轨迹处理最终奖励。只校验配置时使用 `VALIDATE_ONLY=1`。
- 外部交互环境沿用 `--custom-generate-function-path rollout_environment.slime.generate`。让 driver 和 Ray worker 都能导入外部包。普通 GRPO 可使用 `rollout_environment.slime_rewards.post_process_rewards`。纯 MOPD 使用自带的教师提交 hook。Harbor 同步模式配置 `sync_policy_binding: true`、`prefetch_rollouts: false`，部署端使用 `policy_binding=slime_sync`、`llm_url=managed`。训练前后确认引擎、地址和实际发布版本。详细配置见相邻项目的 `docs/HARBOR.md` 和 `docs/MIXED_ROLLOUT.md`，其中旧版 Slime 路径需换成此仓库。

## 小数据集跨轮采样

默认非加权数据源支持一次取样跨过多轮。`--rollout-batch-size` 和 `--over-sampling-batch-size` 都按题组计数，仍需满足后者不小于前者。以 99 条训练题为例，从头请求 256 组会读完两轮，再取下一轮的 58 组。开启 `--rollout-shuffle` 时，每轮都按种子和轮次重排。重复抽到同一道题会获得新的组编号和样本编号，`--n-samples-per-prompt` 决定每组生成几次。

仅指定 `--num-epoch` 时，非空非加权数据集每个计划训练轮次的 rollout 数为 `max(1, dataset_size // rollout_batch_size)`。若批量超过数据集大小，一次 rollout 就可能多次遍历数据。需要准确控制训练批次数时，请指定 `--num-rollout`。

旧版在一次请求跨越多轮时可能把请求的剩余数量写成游标。恢复时，若已发题组数恰好等于 `(epoch_id + 1) * dataset_size`，会将越界游标修正到该轮末尾并记录警告。下一次从新一轮首题开始。无法核实的越界游标会被拒绝，Straw 仍保留原有的检查点回退机制。OPD 加权采样沿用累计抽取次数和独立的领域采样器状态。

## 交互训练与补采上限

使用环境 0.4.1 时，给 Slime 配置 `--dynamic-sampling-filter-path rollout_environment.supervision.keep_trainable_group`。环境会将可补采的服务故障标为无效尝试并写入 `metadata.rollout_record`。未配置过滤器时，环境会直接抛出故障。配置错误和权重不匹配也应立即处理。

- Slime 对每个训练段执行教师 hook，任务 RM 只处理缺分的样本。业务零分和正常截断有效。无效尝试会使整个 prompt 组失效，无法通过动态过滤器的样本不足回退。自定义转换、回放或末端过滤器遗留的无效样本会在归一化前报错。仅需屏蔽有效样本的 token 时设置 `loss_mask`。
- `--rollout-max-consecutive-failures` 默认 32。当前批次连续拒绝达到该组数即报错，接受一组后连续计数清零。动态过滤器主动拒绝的组也计入预算。
- `--rollout-max-resample-groups` 默认为 `max(64, 8 * rollout_batch_size)`，设为 0 可禁止额外补采。同步采样首先允许 `over_sampling_batch_size` 组，之后每次请求都受剩余组数限制。全异步采样按当前批次被剔除并需替换的组数计算。正常运行期间反复以 `ABORTED` 或 `PENDING` 回队的组也会消耗预算，暂停采样时回队的组保留续采资格。单次模型请求、裁判请求和队列读取仍使用各后端的超时设置。
- 预算耗尽会报出 rollout 编号、连续及累计拒绝组数、各原因计数和每种原因最近可用的证据路径。同一无效尝试的多段只记一次。
- 每次权重发布成功后，含断点恢复，管理器都会更新 `rollout_environment_run_version`。训练和评估先为 BFCL memory 准备前置记忆，再分配候选种子。前置对话不计入训练段。直接调用采样函数的独立程序需在每次发布后自行传入新版本。
- 评估按原始尝试计分。在同一尝试中，所有段的评估分必须一致。每个数据集用自身的 `n_samples_per_eval_prompt` 计算 pass@k。总输出长度优先读取 `metadata.episode_output_tokens`。

可用 `python -m pytest -q tests/test_interactive_rollout.py` 运行 CPU 回归。若设置 `SLIME_TEST_BFCL_RELEASE` 指向具备 BFCL 依赖索引的发布目录，还会运行真实 KV 记忆沙盒用例。设置 `SLIME_INTERACTIVE_TEST_DEVICE=cuda` 后，`test_interactive_full_vocab_update` 会在单卡执行一次小规模全词表蒸馏更新。

## A100 上的本地环境

在本机从仓库根目录执行以下命令。交互项目位于相邻目录时加上对应的 Python 路径。

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate slime-0.4.0
export MEGATRON_ROOT="$PWD/local/src/Megatron-LM"
export PYTHONPATH="$PWD:$PWD/../rollout_environment:$MEGATRON_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_MAX_CONNECTIONS=1
source scripts/local-flash-attn.sh
```

当前环境的 Transformer Engine 2.18 在 SM80 上可能选到缺少相应反向内核的 FA4。仓库的 `local/flash-attn2` 供当前 A100、Python 3.12、PyTorch 2.13、CUDA 13 环境使用。它通过 `PYTHONPATH` 加载，保留 Conda 环境原有包。全词表训练、回放、教师与同步 SWE 脚本在发现这个目录时自动加载，换机器或更换 PyTorch 后可设置 `SLIME_FA2_DIR=""` 禁用。直接运行 Python 时须确保训练 worker 也取得相同的 `PYTHONPATH` 和 `NVTE_FLASH_ATTN_V4=0`。多节点部署需在各节点提供相同路径。若自行传入 `--train-env-vars`，请在 JSON 中包含这两个键。

## 主要开销和改动

1. 原 TileLang 实现为学生和教师各保存一份 FP32 大词表矩阵，还保留低精度临时空间。新的实现将 BF16 投影直接送入内核，在寄存器中以 FP32 计算温度变换、统计量和梯度，梯度回写学生投影。主工作区约为 `4 × chunk_tokens × 本卡词表行数` 字节。还需要统计量、模型参数、冻结 head 缓存和训练梯度。Torch 后端复用投影缓冲并减少临时张量。
2. 旧路径重复把训练输入搬回 CPU，并对每条样本单独做 TP 同步。新路径复用 CPU 数据，在同一 microbatch 内按教师合并有效行。TP 组只做一次请求与掩码校验和至多一次 hidden 广播。自定义后处理可能更改输入时，使用处理后的最终值。教师仍返回完整 response 的 hidden，跳过掩码行节省的是 learner 传输和计算。
3. 教师端支持按 token 预算合并已有请求，默认逐条执行。可以从 `TEACHER_BATCH_TOKENS=8192` 起测。待处理请求足够多时才会发生拼批。每条序列仍有独立注意力边界。满缓存时优先处理 learner 正在等待的缺失目标，回收可重算的预取项。观察 `/loads` 的 `capacity_rejections` 和 `speculative_evictions` 判断容量压力。

## 实测结果

在共享的 A100-SXM4-80GB 上使用固定 BF16 输入和 FP32 主梯度。新旧实现轮换先后顺序，每轮热身后用 CUDA Event 计时 4 次前后向，取 6 轮中位数。四卡测试每轮取最慢 rank，包含 TP 归约。下表的主工作区只统计 KL 的持久大矩阵，每卡分别计量。

| 后端和并行度 | 预测位置 × 隐藏维度 × 总词表 | 分块 | 原耗时 | 新耗时 | 原工作区 | 新工作区 |
| --- | --- | --- | --- | --- | --- | --- |
| TileLang TP=4 | 1024 × 2048 × 248320 | 128 | 44.06 ms | 34.72 ms | 91.44 MiB | 30.31 MiB |
| TileLang TP=1 | 512 × 256 × 248320 | 128 | 28.89 ms | 13.77 ms | 363.81 MiB | 121.25 MiB |
| Torch TP=1 | 512 × 256 × 248320 | 128 | 52.78 ms | 46.66 ms | 363.81 MiB | 303.13 MiB |

TP=4 同分块耗时下降 21.2%，每卡新增分配峰值从 95.47 MiB 降至 34.34 MiB。逐位置 KL、学生 hidden 梯度、head 主梯度的新旧最大绝对差分别为 1.43e-6、7.45e-9 和 3.38e-9。小隐藏维度的单卡数据只用于观察大词表的内存开销。

另一次对照在相同四卡输入上轮换分块大小，每个配置测 4 轮，每轮 3 次。大块可以减少 GEMM 和跨卡归约的调用次数。

| `chunk_tokens` | 中位耗时 | 每卡主工作区 |
| --- | --- | --- |
| 128 | 33.97 ms | 30.31 MiB |
| 256 | 21.03 ms | 60.63 MiB |
| 512 | 17.16 ms | 121.25 MiB |
| 1024 | 15.68 ms | 242.50 MiB |

在此 TP=4 配置上建议先测 512。升至 1024 的边际收益较小，工作区再翻倍。TP=1 时相同词表与分块的主工作区约为表中四倍。若单个教师每个 microbatch 的有效行数很少，扩大分块也用不满。保留已有 YAML 默认值，按目标机器显存调整。

以上计时只覆盖输出 head、反向 KL 和梯度，未计入模型主干、rollout、教师服务和权重发布。共享 GPU 上时间会波动。整轮比较可用 `run-opd-replay.sh` 固定轨迹和教师，分别查看等待目标、主干计算、head、更新和发布耗时。回放结果仍需结合在线 rollout 吞吐解读。

## 复现

用仓库内的测量入口检查当前实现，按实际 GPU 空闲情况设置可见设备。

```bash
torchrun --standalone --nproc-per-node=4 -m slime.opd.benchmark \
  --rows 1024 --hidden-size 2048 --vocab-size 248320 --chunk-tokens 512 \
  --backend tilelang --iterations 4 --rounds 6

python -m pytest -q tests/test_full_vocab_opd.py tests/test_opd*.py
```

本机 `local/verification-mopd/` 保留了原始测量、基线对照脚本、FA2 构建材料及验证脚本。环境 0.4.1 直接运行同级仓库的原始测试。此目录不随 Git 分发。`compare_tp.sh` 从合并提交导出基线，无需切换工作树。`chunk_sweep.py` 使用上述四卡设置。

```bash
bash local/verification-mopd/compare_tp.sh
torchrun --standalone --nproc-per-node=4 local/verification-mopd/chunk_sweep.py
```
