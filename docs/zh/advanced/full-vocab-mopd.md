# 全词表 MOPD：实现与运行

0.4 迁移细节、A100 环境和分块实测见[迁移与性能验证](mopd-0.4.md)。MoE 多卡配置见[专家并行与调优](mopd-ep.md)。早期设计文档中的嵌套 YAML 仍是方案示意；实际配置参见 [full-vocab.yaml](../../../examples/on_policy_distillation/full-vocab.yaml)。

## 实现范围

- `train_mopd.py`：独立 rollout、learner、外部 teacher 三池，可选单批 rollout 预取。checkpoint 批次不预取下一批，避免保存超前的采样 cursor。
- `slime.opd.teacher_server`：每个冻结 teacher 副本使用独立的 `torchrun` TP/EP 进程组。使用 Megatron 主干，不创建 optimizer/DDP、不执行 LM head，返回最终 norm 后的 response 预测位置 hidden。
- `slime.opd.linear_kl`：自定义 autograd 覆盖两端 head 和 `KL(student || teacher)`，默认在前向中按 token 块计算学生梯度，teacher 不求梯度。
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

## 不同宽度的教师

每个教师的 `hidden_size` 取自自己的 `GET /info`。同一微批可以同时使用 2048 维学生、4096 维教师 A 和 5120 维教师 B。每组教师 hidden 与自己的冻结 head 相乘，学生和教师在相同的词表上计算 KL，无需在两个 hidden 空间之间加投影层。

接入不同架构时，将核对过的教师 `model_hash` 填入 `opd.teachers.<教师名>.model_hash`，值为教师模型配置的 64 位小写十六进制 SHA256。省略该字段时按学生模型配置和宽度校验。所有教师必须与学生共享 tokenizer 和有效词表，同一教师的同版本副本必须有相同的宽度和 `head_hash`。替换教师服务实现时沿用上面的 HTTP 接口和 BF16 safetensors 格式。

TP 组长按教师分组，将有效行写入一个扁平缓冲区。各 rank 先核对请求、行索引、分组宽度及下载错误，再做一次 TP 广播，随后按各组的实际宽度恢复二维视图。冻结 head 缓存至少需要容纳同一微批所有不同教师的分片，BF16 下所需字节数为 `2 × 每卡词表行数 × 各教师宽度之和`。

TP=1 时可用 `opd.head_parallel_size` 在节点内沿 DP 维度切分词表。默认 1 保持原有计算路径。开启后按整个 head 组的教师并集计算缓存预算。每卡仍保留完整的学生参数，学生输出投影只使用本卡的词表区间。建组规则、梯度推导和实测见[专家并行与调优](mopd-ep.md)。

## Learner 整批预取

以下为 `opd` 下的默认设置，适用于稠密模型和 MoE。

```yaml
opd:
  hidden_prefetch: true
  hidden_prefetch_bytes: 536870912
  hidden_prefetch_per_endpoint: 4
```

每个 TP 组长在收到排好微批次的 CPU 数据后，按 `micro_batch_indices` 启动本 DP rank 当前 rollout 的请求。预取可跨多个 optimizer step，独立于下一批采样开关 `prefetch_rollouts`。同步 R3 训练可保持 `prefetch_rollouts: false`。自定义后处理导致 `_opd_cpu_inputs` 缺失时使用同步取数。请求顺序、掩码或宽度不符会报错。旧配置 `ep_prefetch_hidden` 仍可单独使用，加载时会提示迁移。

独立进程负责 HTTP、重试和解析。每个进程对同一个 endpoint 默认最多发出 4 个并发请求，总并发上限 16，滑动窗口最多 32 条样本。404 触发带 `learner_request` 的重提，轮询间隔从 5 ms 指数退避至 200 ms。读完并通过校验的请求由后台分批释放，沿用逐 ID 的 DELETE 接口。

每个 TP 组长按需注册最多 512 MiB 的共享主机内存，跨 rollout 复用。只保存掩码非零的监督行。教师支持行选择时网络也只传这些行，见下一节。预算可以小于一个微批，至少要容纳最大的单条监督数据，即 `2 × 有效行数 × 对应教师宽度` 字节。HTTP 临时缓冲、请求元数据和冻结 head 另计。侧流提前拷贝至多一个微批，计算流按事件接收，DMA 完成后才复用主机区间。checkpoint 保留训练进度和教师身份，恢复时按当前排程重建预取队列。

排查等待时先看 `perf/opd_target_wait_s`，它记录消费端等待结果的时间。并行下载的 `perf/opd_hidden_download_s` 可相互重叠。用 `perf/opd_hidden_prefetch_queue_depth_max`、`perf/opd_hidden_prefetch_inflight_bytes_max` 和 `perf/opd_hidden_prefetch_pinned_bytes_max` 检查窗口大小。`perf/opd_hidden_prefetch_lead_s_mean` 衡量数据在主机就绪到消费的提前量，`perf/opd_hidden_prefetch_fallbacks` 记录缺少 CPU 输入的回退次数。

## 教师只回传监督行

```yaml
opd:
  row_selection: auto  # auto | required | "off"
```

使用独立 Agentic 监督钩子时，先将所有生成和训练节点的 `milu-rollout-environment` 升至 0.4.2 或更新版本。0.4.1 仍使用旧摘要，启用行选择会报 `hidden_target_token_mismatch`，升级前可用 `row_selection: 'off'`。

rollout 提交时附带 `rows`，即 `loss_mask=1` 的 response 行，编码为升序、不相邻的半开区间，例如 `[[0, 120], [180, 300]]`。`rows` 计入 `request_id`，教师只为这些行做 D2H、序列化和传输，缓存预算也按这些行计算。prefill 仍覆盖完整上下文。整条被屏蔽的样本不提交。

教师在 `GET /info` 的 `features` 中声明 `row_selection`。`auto` 遇到旧教师时回退为完整响应，并记录 `perf/opd_teacher_row_selection_fallback_mean`；`required` 遇到旧教师直接报错；`off` 不发送 `rows`。不带 `rows` 的请求沿用原 `request_id` 和行为，新教师兼容旧 learner。该选项只影响传输，不参与采样指纹，可在恢复时修改。

learner 按最终的训练掩码取数。rollout 后处理只去掉了部分行时，从返回行中再筛一次；若新增了未提交的行，释放旧 ID，按最终掩码重新提交，记录 `perf/opd_hidden_selection_resubmits`。结果响应带 `X-OPD-Rows`，与请求行数不符时报错。

`perf/opd_teacher_selected_rows_mean` 与 `perf/opd_teacher_response_rows_mean` 之比为提交的选中比例。`perf/opd_teacher_skipped_mean` 为整条跳过的比例。learner 端用 `perf/opd_hidden_returned_rows` 和 `perf/opd_hidden_needed_rows` 核对实际下载行数，`perf/opd_hidden_skipped_samples` 计不发 GET 的样本，教师 `/loads` 的 `counters.returned_rows` 计已序列化的行数。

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

## 全词表 head 的前向求梯度

`opd.fused_backward` 默认开启。Torch 和 TileLang 都会在每个块计算完逐行 KL 后立即计算学生 logits 梯度。两次投影加上 `dH`、`dW` 共四次大矩阵乘法。TP 在前向归约 `dH`。每个教师分组只保存有效行的 BF16 `dH`、FP32 行权重和对学生参数的引用，复用既有词表工作区。

设第 \(r\) 行属于片段 \(i\)，其掩码为 \(m_r\)，整条轨迹在本次更新中的掩码总和为 \(D_i\)。学生 KL 行的上游梯度为

\[
w_r = s_{\rm opt}\, c\, \frac{N_{\rm DP}}{B_{\rm step}}\,
      \frac{m_r}{\max(1,D_i)}.
\]

其中 \(s_{\rm opt}\) 来自优化器的 loss scale，\(c\) 是 `opd.coefficient`，\(B_{\rm step}\) 是本次更新实际全局轨迹数。Slime 的微批数乘数与 Megatron 的除数抵消，代码保留两步运算以对齐浮点舍入。分母直接使用 `rollout_mask_sums`，涵盖落在其他微批的同轨迹片段。EP 使用普通数据并行组的大小，专家数和 TP 大小不引入额外乘数。

训练前向已将 `dW` 写入 FP32 `weight.main_grad`。反向先用 `torch.allclose(rtol=1e-6, atol=0)` 校验实际权重，再返回保存的 `dH` 和供 DDP hook 使用的占位梯度。校验失败必须丢弃该步梯度，检查损失缩放后重跑。自定义损失或对照实验可在启动前设 `opd.fused_backward: false`，恢复反向重算投影。纯前向请使用 `torch.no_grad()` 或 `torch.inference_mode()`，避免在探测时累加梯度。

## 同步 MoE 学生的路由重放

在线训练和固定轨迹回放都采用 R3。在原 MoE 训练命令末尾添加 `--use-rollout-routing-replay`，设置 `opd.prefetch_rollouts: false`。训练端复用生成时学生实际选择的全局专家编号，用当前学生分数计算门控权重并保留梯度。冻结教师按自己的权重独立路由。全词表反向 KL、掩码和归一化方式保持不变。

沿用上文的环境变量，将模型预设和检查点换成对应的 MoE 学生。离线命令还需要配置 `REPLAY_DATA` 和 `OPD_BENCHMARK_TEACHER_ID`。

```bash
bash examples/on_policy_distillation/run-full-vocab.sh --use-rollout-routing-replay
bash examples/on_policy_distillation/run-opd-replay.sh full --use-rollout-routing-replay
```

每个样本需要 `[len(tokens)-1, num_layers, moe_router_topk]` 的整数专家编号，包含 prompt 和被 loss mask 屏蔽的上下文。只有真实 MoE 层参与重放。缺失、越界或重复的 top-k 编号会在校验时被拒绝。末尾无预测目标的 token 和组批 padding 单独补齐。归档缺少路由时应重新采集带路由的轨迹。使用 Straw 存储时，可通过 `--routing-replay-prefetch-microbatches` 控制本地磁盘预读，这与跨批生成预取独立。

使用无容量丢弃的 top-k 路由，关闭 `--moe-router-fusion`，不使用 sinkhorn 或 quantile balancing。整层重计算在反向再次重放路由，`MOPD_RECOMPUTE=selective` 的 `moe_act` 和 `none` 只在前向重放。每次优化器更新前校验各层的路由消费次数。重放缓存只在当前批次内有效。

使用 `--routing-agreement-interval 10` 可每 10 个 rollout 诊断一次学生路由。指标、滞后分桶与逐层日志见[路由一致率](policy-mismatch.md#路由一致率)。

在共享的 8 张 A100 上，用 `run-opd-replay.sh full` 对照关闭与每批开启诊断。单层 Qwen3 MoE 学生宽度 128，8 个专家，top-2，TP=1、EP=8，教师宽度 1024。每批 64 个长度为 640 的样本，计入 40,896 个真实路由行。20 批的 `workload_hash`、KL 和梯度范数逐批相同。去掉前两批后，耗时均值如下。

| 每批耗时 | 关闭 | 每批开启 | 变化 |
| --- | ---: | ---: | ---: |
| `perf/actor_train_time` | 707.38 ms | 717.71 ms | +1.46% |
| `perf/opd_learner_s` | 746.41 ms | 754.64 ms | +1.10% |
| `perf/opd_learner_compute_s` | 691.73 ms | 684.30 ms | −1.07% |

配对后的 actor 训练耗时差标准差为 65.85 ms，波动大于均值差。独立测量 4096 行、128 个专家、top-8 的 FP32 softmax router，诊断的单层额外耗时中位数约 0.39 ms。该测量使用 GPU 上已有的重放编号，不含打包和批末日志。生产模型的增量需按实际层数和序列长度复测。

## 验证与测量

```bash
python -m pytest tests/test_routing_agreement.py tests/test_opd_routing.py tests/test_opd_ep.py
python -m pytest tests/test_full_vocab_opd.py tests/test_opd_runtime.py tests/test_opd_tp.py \
  tests/test_opd_megatron_integration.py tests/test_opd_training_step.py tests/test_opd_teacher_server.py \
  tests/test_opd_row_selection.py tests/test_opd_prefetch.py
python -m slime.opd.benchmark --compare-backward --rows 1024 --chunk-tokens 512 --rounds 7
torchrun --standalone --nproc-per-node=4 -m slime.opd.benchmark --compare-backward --rows 1024 --chunk-tokens 512 --rounds 7
```

基准默认使用前向求梯度，单测重算路径加 `--no-fused-backward`。用 `--compare-backward` 在同一组输入上交替计时，报告每轮最慢 rank 的耗时、中位数、工作区和跨 rank 最大绝对误差。基准只包含两个 head、KL 和学生梯度计算。测量 learner 时，固定学生初始权重、教师和带路由的回放文件，只切换 `opd.fused_backward`。验证每轮 `opd/workload_hash` 相同并排除预热轮，再对比 `perf/opd_head_loss_s` 和 `perf/opd_learner_compute_s`。哈希覆盖 token、掩码、响应长度和领域，路由编号需另行核对。

### 前向求梯度的本机测量

共享 A100-SXM4-80GB，BF16 投影，FP32 主梯度，1024 行，`chunk_tokens=512`。每轮连续执行 5 次前后向，交替顺序测 7 轮。TP=4 使用完整目标 head 尺寸。单卡只剩约 4 GiB，分两组分别保留目标隐藏维度和目标词表大小。

| 后端 | TP | H | V | 重算 | 前向求梯度 | 耗时下降 | 两种路径每卡词表工作区 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TileLang | 4 | 2048 | 248320 | 17.72 ms | 12.92 ms | 27.1% | 121.25 MiB |
| TileLang | 1 | 2048 | 62080 | 16.90 ms | 12.98 ms | 23.2% | 121.25 MiB |
| TileLang | 1 | 384 | 248320 | 20.84 ms | 17.12 ms | 17.9% | 485 MiB |
| Torch | 4 | 2048 | 248320 | 35.39 ms | 26.60 ms | 24.8% | 303.125 MiB |
| Torch | 1 | 2048 | 62080 | 33.89 ms | 26.47 ms | 21.9% | 303.125 MiB |

五组输入的逐行 KL、学生 hidden 梯度和 head 主梯度最大绝对差均为 0。工作区统计只计算持久词表缓冲。TileLang 的分配峰值持平。Torch 的分配峰值增加约 3.98 MiB，前向计算统计量时已分配保存 `dH` 的空间。

本机另用单层 Qwen3 MoE 小模型跑 R3 离线回放。学生 H=128、V=16384、4 个专家、top-2、EP=2，教师为独立 Megatron 服务。160 条轨迹由初始 Hugging Face 学生生成，生成时记录路由。两次回放的 20 个批次逐一匹配 `workload_hash`，每批 KL 的 token 均值完全一致。排除前两批，剩余 73728 个监督 token 的每批平均耗时如下。

| 指标 | 重算 | 前向求梯度 | 耗时下降 |
| --- | ---: | ---: | ---: |
| `perf/opd_head_loss_s` | 6.26 ms | 4.08 ms | 34.8% |
| `perf/opd_learner_compute_s` | 573.21 ms | 569.69 ms | 0.6% |

低显存条件下梯度收尾阶段平均每批约 490 ms，包含框架的缓存清理。learner 耗时中位数从 563.27 ms 变为 567.33 ms。这里无法确认整步有稳定提速。结果仅覆盖小模型训练端和固定轨迹，线上 SGLang 采集及完整 19B-A3B 仍需单独验证。

当前要求纯文本、BF16、无 bias 的 head、PP=CP=1。拒绝 VPP、MTP、FP8、partial rollout 等未适配组合。teacher 每副本常驻一个主干，数量受 GPU 容量限制，没有 CPU/NVMe 主干换入换出。权重发布复用原实现，尚非双 snapshot 完全异步 publisher。固定 workspace 覆盖大型 OPD vocabulary 临时张量，不代表整个框架零动态分配。

### 冻结输出层的预检、填充与缓存

完整词表训练在恢复状态和建立并行组之后、首批生成之前，按实际学生输出层检查每个教师副本。有效词表和 tokenizer 必须匹配，异构教师需配置独立的 `model_hash`。教师 TP 与学生 TP 可以不同。协议 1 的 `/info` 增加 `head_shard_v1` 能力、`head_dtype=BF16` 和 `padded_vocab_size`。有效行摘要仍覆盖 `[0,vocab_size)`。带能力的服务通过 `HEAD /head?start=…&count=…` 校验请求，不序列化权重。旧服务只试读分片内最后一个有效行。客户端先检查 HTTP 状态，再检查响应头、权重版本、摘要、宽度、行数和类型。

学生多出的填充行在本地补零。教师不能提供的有效行不能用零代替。启动时每个实际分片须满足 `rows × teacher_hidden_size × 2 ≤ head_cache_bytes`，多个教师共用一个微批次时，运行中再验证共同驻留的字节总量。冻结 head 首用时才下载。稠密 DP 可配置 `dense_share_heads: true` 并保留 `ep_share_heads: true`，按相同词表分片由 DP leader 下载并广播，包含跨节点 DP。共享集合超预算时沿用有界 LRU。稠密共享默认关闭，EP 和 head parallel 原有选项保持不变。

### 精确预测熵

`student_entropy_interval` 与 `teacher_entropy_interval` 独立控制，默认均为 0。设为正整数 N 时在 `train/step % N == 0` 记录。先对各自的 logits 除以对应的 `student_temperature`、`teacher_temperature`，再计算有效词表上的熵，单位为 nat。设减去全局行最大值后的 logits 为 x，则 H = log(Σ exp(x)) − Σ x exp(x) / Σ exp(x)。复用同一分块投影和 FP32 行统计，两个可选矩随现有 TP 或 head 组的 SUM 一起归约。没有新增投影、整段 logits 缓存或教师请求。

只取 loss mask 非零的生成行，去除提示词、环境观测和 padding。head 分片返回本地所有的行，DP 汇总所有微批次的熵之和与有效 token 数，再相除。TP 副本不重复计数。该分母独立于原有按样本归一化的 KL 损失。训练日志与 W&B 使用 `train/opd_student_entropy`、`train/opd_teacher_entropy`、`train/opd_entropy_tokens`、`train/opd_entropy_valid`。零行时有效标记为 0 且不报均值。`opd_metrics.jsonl` 的 `opd/entropy_steps` 保留各次更新的步号和同一组指标，只有一个采样步时也写入顶层。采样负对数概率仍按原定义记录。
