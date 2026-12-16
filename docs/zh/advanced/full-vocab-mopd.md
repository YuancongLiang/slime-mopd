# 全词表 MOPD：实现与运行

0.4 迁移细节、A100 环境和分块实测见[迁移与性能验证](mopd-0.4.md)。MoE 多卡配置见[专家并行与调优](mopd-ep.md)。早期设计文档中的嵌套 YAML 仍是方案示意；实际配置参见 [full-vocab.yaml](../../../examples/on_policy_distillation/full-vocab.yaml)。

## 实现范围

- `train_mopd.py`：独立 rollout、learner、外部 teacher 三池，可选单批 rollout 预取。checkpoint 批次不预取下一批，避免保存超前的采样 cursor。
- `slime.opd.teacher_server`：每个冻结 teacher 副本使用独立的 `torchrun` TP/EP 进程组。使用 Megatron 主干，不创建 optimizer/DDP、不执行 LM head，返回最终 norm 后的 response 预测位置 hidden。
- `slime.opd.linear_kl`：自定义 autograd 覆盖两端 head 和 `KL(student || teacher)`，按 token chunk 重算，teacher 不求梯度。
- `slime.opd.tilelang_kl`：SM80+ FP32 行统计与 dZ kernel，显式输出 buffer。动态行数避免为每种尾块长度重新编译；GEMM 使用 PyTorch/cuBLAS，TP 使用 NCCL。
- 领域加权抽样、teacher 多副本、head 缓存、二进制 hidden、版本/shape/tokenizer 校验、策略滞后与恢复状态。
- 旧 RL/SFT/sampled OPD 默认路径保留；未启用时不加载新 kernel 或创建 teacher 服务。

## 环境与部署

使用 Slime 环境，并让完整 Megatron 源码可导入，而不只有 `megatron.core`。例如在启动 Ray 和 teacher 之前设置：

```bash
export MEGATRON_ROOT=/root/Megatron-LM
export PYTHONPATH="$MEGATRON_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_MAX_CONNECTIONS=1
```

本机在 Slime 0.4、PyTorch 2.13.0+cu130、TileLang 0.1.12、A100-SXM4-80GB 上做了验证。选择 `backend: tilelang` 时需要与 CUDA 环境匹配的 TileLang；选择 `backend: torch` 可使用分块参考实现，不导入 TileLang。普通 sampled OPD 不增加此依赖。

主布局：两个互通 IB 的节点分别放 8 卡 learner 和 8 卡 rollout；两个 TCP 节点运行 teacher 服务。teacher 不需要加入训练 Ray 集群，也不共享 learner WORLD。若 teacher 节点加入 Ray，不要重复分配已被独立 teacher 占用的 GPU。

YAML 可选 `placement.learner_nodes` / `rollout_nodes` 使用实际 Ray 节点 IP，限制两个资源池放置；每个选中节点分配相同 GPU 数。不配置时沿用 Slime 原资源分配方法。teacher 的节点、GPU mask、TP 和 EP 由独立服务启动命令决定。

## 启动 Teacher

在 teacher 节点、仓库根目录运行一个 2B 副本，checkpoint 可为 HF 或 Megatron 权重：

```bash
export MODEL_PRESET=scripts/models/qwen3.5-2B.sh
export HF_CHECKPOINT=/models/qwen3.5-2b
export TEACHER_CHECKPOINT=/checkpoints/math-rl
export TEACHER_ID=math_rl
export TEACHER_VERSION=math-step-1000
export TEACHER_TP=1
export TEACHER_PORT=7999
CUDA_VISIBLE_DEVICES=0 bash examples/on_policy_distillation/serve-hidden.sh
```

增加 teacher 使用不同 ID/版本、checkpoint、端口与 GPU mask；增加同一 teacher 的副本保持 ID/版本/checkpoint 相同，将副本 URL 加入其 `endpoints`。版本必须不可变。TP=2 时使用例如 `CUDA_VISIBLE_DEVICES=0,1`，一个副本不能跨 TCP 节点。

接口为 `GET /info`、`GET /loads`、`POST /submit`、`GET /result/{id}`、`DELETE /result/{id}`、`GET /head?start=...&count=...`。hidden/head 使用 safetensors 二进制，不传 JSON 浮点数组或 pickle。

默认每副本最多 1024 个请求、约 8GiB 请求/目标预算、32K 上下文和 3600 秒 TTL；对应 `--opd-server-max-requests`、`--opd-server-max-bytes`、`--opd-server-max-context`、`--opd-server-ttl`。模型、CPU head、计算工作区和序列化临时内存另计。队列满返回 429，rollout 延迟获取目标，learner 消费时重新提交，避免整个 global batch 等待缓存腾空。单请求超预算直接拒绝，不截断序列。

可选设置 `TEACHER_BATCH_TOKENS=8192` 或传入 `--opd-server-batch-tokens 8192`。教师把已排队的多条独立序列拼成一次前向，按输入总 token 数控制预算，不等待凑批。默认值 0 保留逐条处理。超出拼批预算且符合上下文限制的单条请求独立运行。缓存满时，learner 的缺失目标可抢占尚未被消费的预取项，正在计算和已有 learner 等待的目标受保护。可从 `/loads` 的 `counters` 查看 `prefill_batches` 和 `speculative_evictions`。

## 配置与数据

`teachers` / `domains` 不限制为 7 个；每领域指向一个 teacher，可设非负有限权重。按权重比例随机抽样，不是每步严格等额配额，也不再次将采样权重乘到 loss 上。所有正权重领域必须有样本。

```json
{"prompt":[{"role":"user","content":"计算 12 × 13。"}],"metadata":{"domain":"math"}}
```

默认读取 `metadata.domain`，用 `opd.domain_key` 更换字段名。0.4 的加权采样从 `--prompt-data` 加载数据，恢复时校验数据集与采样配置。

每轨迹只有一个 teacher。hidden 仅由负责样本的 learner TP rank 0 从网络获取，再在 TP group 内广播；teacher TP 可以不同于 learner TP。同一 microbatch 内只对 loss mask 非零的预测行做 head 计算，按 teacher 聚合后一次广播。有效词表从 HF text config 读取，仅排除 Megatron 对齐 padding。

loss 按完整 rollout 的有效 response token 数归一化，再沿用 Slime 的全局 batch/梯度累积缩放。跨片段的完整 rollout 保持 `rollout_mask_sums` 分母。

## 启动训练

Ray 集群和所有 teacher 服务就绪后，从仓库根目录运行：

```bash
export MODEL_PRESET=scripts/models/qwen3.5-2B.sh
export HF_CHECKPOINT=/models/qwen3.5-2b
export STUDENT_CHECKPOINT=/checkpoints/student-init
export OPD_CONFIG=examples/on_policy_distillation/full-vocab.yaml
export PROMPT_DATA=/data/prompts.jsonl
export SAVE_DIR=/checkpoints/mopd-2b
bash examples/on_policy_distillation/run-full-vocab.sh --finetune
```

示例 YAML 中域名和版本须替换为实际服务信息。首次从既有 RL checkpoint 开始新 MOPD 任务可加 `--finetune`；续训指向 MOPD checkpoint，并移除该参数。

| 模型 | Learner 起测设置 | Teacher 起测 |
| --- | --- | --- |
| 2B | `LEARNER_TP=1 PACKED_TOKENS=8192` | TP=1 |
| 9B | 使用 9B preset，`LEARNER_TP=2 PACKED_TOKENS=4096`，脚本末尾加 `--sequence-parallel` | TP=1 |
| 剪枝 19B-A3B | 真实剪枝 preset/config；候选 `LEARNER_TP=1 LEARNER_EP=8 PACKED_TOKENS=4096` | 节点内 TP=2，需实测 |

新增 2B preset 对应[官方 config](https://huggingface.co/Qwen/Qwen3.5-2B/raw/main/config.json)，保留共享 embedding。19B 不用原 35B 的层数/专家数冒充剪枝结构；实际 config 尚需提供，不能声称已验证真实 19B 训练。

默认 GBS=128、每 prompt 一条 rollout、总长 32K、response 上限 16K。`PACKED_TOKENS` 是 packing budget，不保证单条超长轨迹显存可行。`head_cache_bytes` 必须容纳一个 microbatch 涉及的冻结 head 分片，否则报错。

`prefetch_rollouts: true` 开启单批预取。`max_policy_lag_optimizer_steps` 默认 1，检查实际 optimizer step 滞后；发布版本另有映射。轨迹不能混用 student 版本。一个 rollout batch 执行多个 optimizer step 时需重新设置上限。

模型/optimizer 保持原 checkpoint 格式，额外状态写入 `rollout/opd_state_<rollout_id>.json`，记录更新计数、发布版本映射、teacher head hash 和配置。领域 RNG/cursor/buffer 随 global dataset 状态保存。修改 endpoint/性能参数可迁移；更改 teacher 版本或领域采样语义拒绝精确恢复。评估继续使用评估数据集自己的 reward 配置或 `--rm-type`，不调用 hidden reward hook。

## 同步 MoE 学生的路由重放

在原 MoE 训练命令末尾加一个重放参数。两种模式默认关闭，都要求 `opd.prefetch_rollouts: false`。每批只做一次优化器更新时可将 `opd.max_policy_lag_optimizer_steps` 设为 0。TP、SP、EP 和显存设置见[专家并行说明](mopd-ep.md)。

| 选项 | 学生的专家编号来源 | 适用情况 |
| --- | --- | --- |
| `--use-rollout-routing-replay`（R3） | 生成时由 SGLang 返回 | 在线训练首选。可对齐生成和训练选择的专家，增加路由传输和存储开销 |
| `--use-routing-replay`（R2） | 本批更新前由 Megatron 学生无梯度前向记录 | 生成端无法提供路由，或回放旧轨迹。额外执行一次主干前向，跳过词表投影和教师请求 |

R3 自动启用重放机制，两个选项同时传入时采用 R3。R2 只保证训练阶段复用记录的专家，无法恢复推理端未保存的专家编号。两者均用当前学生分数重新计算门控权重并保留梯度。冻结教师始终按自己的权重独立路由。全词表反向 KL、掩码和归一化方式保持不变。

沿用上文的环境变量，将模型预设和检查点换成对应的 MoE 学生后，在线 R3 和离线 R2 分别可按以下方式运行。离线命令还需要按回放脚本配置 `REPLAY_DATA` 和 `OPD_BENCHMARK_TEACHER_ID`。

```bash
bash examples/on_policy_distillation/run-full-vocab.sh --use-rollout-routing-replay
bash examples/on_policy_distillation/run-opd-replay.sh full --use-routing-replay
```

R3 每个样本需要 `[len(tokens)-1, num_layers, moe_router_topk]` 的整数专家编号，包含 prompt 和被 loss mask 屏蔽的上下文。只有真实 MoE 层参与重放。缺失、越界或重复的 top-k 编号会在校验时被拒绝。末尾无预测目标的 token 和组批 padding 单独补齐。归档缺少路由时显式选 R2。R3 使用 Straw 存储时，可通过 `--routing-replay-prefetch-microbatches` 控制本地磁盘预读，这与跨批生成预取独立。

使用无容量丢弃的 top-k 路由，关闭 `--moe-router-fusion`，不使用 sinkhorn 或 quantile balancing。整层重计算在反向再次重放路由，`MOPD_RECOMPUTE=selective` 的 `moe_act` 和 `none` 只在前向重放。每次优化器更新前校验各层的路由消费次数。重放缓存只在当前批次内有效。

## 验证与测量

```bash
python -m pytest tests/test_opd_routing.py tests/test_opd_ep.py
python -m pytest tests/test_full_vocab_opd.py tests/test_opd_runtime.py tests/test_opd_tp.py \
  tests/test_opd_megatron_integration.py tests/test_opd_training_step.py tests/test_opd_teacher_server.py
python -m slime.opd.benchmark --rows 512 --hidden-size 2048 --vocab-size 248320 --chunk-tokens 256
torchrun --standalone --nproc-per-node=2 -m slime.opd.benchmark --hidden-size 4096 --chunk-tokens 512
```

基准包含两个 head、KL、重算、student dH/dW，预热后计时并报告显存。它不包含主干、rollout、teacher prefill、网络与权重发布，不能当作完整训练 tokens/s。

本机 A100 已验证 dense 对照、TileLang、TP/SP、Megatron `main_grad`、共享/非共享 head、真实独立 teacher 服务。尚无四节点网络、真实三个模型训练或 H100 实测。H100 按真实 CUDA target 编译同一 kernel，不自动开启 FP8。

本次验证共 92 项通过：34 项新增 MOPD 测试（含 TP=1/2 独立服务）及 58 项既有回归测试；另通过 Ruff、启动脚本语法和 `git diff --check`。独立服务测试使用临时生成的小型 HF 模型，梯度集成测试使用小型 Megatron GPT，不能替代真实 Qwen 混合注意力/MoE 模型的端到端验收。

当前要求纯文本、BF16、无 bias 的 head、PP=CP=1。拒绝 VPP、MTP、FP8、partial rollout 等未适配组合。teacher 每副本常驻一个主干，数量受 GPU 容量限制，没有 CPU/NVMe 主干换入换出。权重发布复用原实现，尚非双 snapshot 完全异步 publisher。固定 workspace 覆盖大型 OPD vocabulary 临时张量，不代表整个框架零动态分配。
