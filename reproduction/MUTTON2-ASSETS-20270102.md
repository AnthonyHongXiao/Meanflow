# MUTTON2-ASSETS-20270102 · 只交接已有文件

> **盘点已完成。请按[第二阶段交付请求](MUTTON2-DELIVERY-20270102.md)交付 R041、R040。** 下文为已完成的第一阶段说明，无需重复盘点。

**给连接 181、112 的同事或助手**
下次同步请先回执，再只读查找项目已有文件，回传脱敏清单。先回 XL/2 的结果，其他条目可以分批。**本单在 181 和 112 上的实验数为零。所有新实验由请求方本人在 Mutton2 执行。**

- 仅查看获授权的项目文件名、大小、已有校验记录、配置、日志和索引。不要扫描整盘、读取整套数据或为本单重新计算大文件哈希。暂时看不到哪台就标记哪台。
- 不占 GPU，不提交、改变或停止任何作业。不要训练、重放、推理、测 FID、跑探针、加载权重、转换格式、补导出 EMA 或运行旧实验脚本。不要移动、清理、覆盖或恢复任何文件。
- **第一次只在 GitHub 回传小清单**。不用登录 Mutton2。收到请求方点名的文件 ID 后，再通过双方约定的私有渠道交付已有原件。不要把权重、数据集、样本、凭据、私有路径或下载令牌放进 Git、Git LFS 或回执。

[逐项清单与历史哈希](MUTTON2-ASSETS-20270102.csv) · [机器可读任务](MUTTON2-ASSETS-20270102.json)

## 1. 首次回复请先回答这三个问题

| 需要核实的内容 | 第一批 ID | 如果没有 |
|---|---|---|
| ZhuYu SiT-XL/2 同一条共享边界后训练轨迹，9,000 次更新后是否有完整断点和所有分片？ | XL-FULL-9K | XL-FALLBACK 列最近的更早完整点，如 6K。较晚的点另列实际步数，不能用于恢复到 9K。 |
| 该轨迹有无 6K、24K 已导出的 EMA？9K 的 EMA 还在吗？ | R041、R040、R042 | 列出包含相应 EMA 的现有原件及其说明文件。缺失就标记，源端无需补做。 |
| 对应版本的训练代码、数据索引、评测器能否定位？ | XL-CODE、XL-DATA、EVAL-CODE、VAE、INCEPTION、FID-REF | 能确定哪几项先回哪几项。已有仓库版本可直接报 commit 和相对路径。 |

### 核对 XL/2 身份

- 目标为 ImageNet-256、ZhuYu MeanFlow SiT-XL/2 起点、共享边界 iMF 后训练，运行名 `imagenet-xl-imf-bellman-20261223`，配置 `xl_imf_xt_w1_p50`。原始发布文件 SHA-256 为 `53e10388a188a1c16eadfabcb515916885373aae9497e73067a70788b3efec45`。
- 关键字段为 `method=imf_bellman`、`bellman_space=state`（XT）、β = 0.1、`ratio_r_not_equal_t=0.5`、lr = 3e-6、有效 batch = 256、seed = 137。步数从本次后训练开始计。原生双头 iMF、Snap、VT、其他 P 的文件请分开，不能代用。
- 查找依据为[配方](../paper/data/training_recipes.csv)、[逐步结果](../paper/data/imagenet.csv)、[历史导出记录](results/je-split-02/ema_checks.json)和[保留清单](RETENTION-20261230.csv)。历史哈希只证明当时有这个文件，当前存留情况待核实。

### XL-FULL-9K 与 XL-CODE 要核实什么

以更新 9,000 完成、下一步为 9,001 为准。按已有说明记录每项为 `yes / no / unknown`。只见文件名时保持 unknown。若有多个分片，请列逻辑文件名、容量、已有哈希、分片总数及缺片编号。

| 组件 | 需要的已有材料 |
|---|---|
| 训练状态 | 在线模型、EMA、全局步数、Adam 一二阶矩与 step、参数组及顺序、调度器、混合精度 scaler（如使用），含对应索引和各 rank 的分片。 |
| 随机性和进度 | Python、NumPy、PyTorch CPU、各 rank CUDA RNG，数据 sampler 的 epoch、游标和 shuffle seed，增强、时间、类别丢弃与噪声生成器，梯度累积位置。只需说明是否保存，具体状态随私有原件交付。 |
| 实际执行版本 | 训练入口、启动配置、提交号、未合并改动标识、依赖版本、精度、world size、每卡 batch、累积步数。若有 9K–12K 的旧日志及评测 JSON，先列索引。 |
| 模型和损失 | 实际 XL 的 `sit.py`、`imf_loss.py`、`obs_bellmanflow_sweep_loss.py`、`parametrization.py` 或等价模块、数据加载和保存恢复实现。只需给与仓库不同的版本索引。现有 [L/2 实现](results/posttrain-t12-01/L-shared-boundary/imf_loss.py)仅用于辨认接口。 |

配方核对项包括共享边界 b(x,t) = u(x,t,t)，XL 的 learn_sigma 开关及速度通道切分，Adam (0.9, 0.95)、eps 1e-8、无权重衰减、裁剪 1、EMA 0.9999、恒定学习率。时间策略 v0 的 μ = −0.4、σ = 1，标签丢弃 0.1，ω = 0.2、κ = 0.92、引导区间 [0, 0.75]。辅助项从第 751 次更新起，跨度大于 0.02。若实际记录不同，保留原值并注明差异。

**单独的 R042 只含 EMA。** 即便有相同步数的在线权重，缺少 Adam 也无法原样续训。若只缺 RNG 或数据游标，请明列，接收方会区分新配对分支和精确历史重放。

## 2. 可独立交付的 EMA 与评测资源

| 优先级 | 现成导出文件，若有请连同同名 JSON 一起列出 | 对应 ID |
|---|---|---|
| P0 | `xl-6000-ema.pt`、`xl-24000-ema.pt` | R041、R040 |
| P0 | `xl-9000-ema.pt` | R042 |
| P1 | `b-6000-ema.pt`、`b-24000-ema.pt` | R032、R031 |
| P1 | `l-6000-ema.pt`、`l-24000-ema.pt`，24K 位于续训记录中 | R038、R037 |
| P2 | B/2 的 β = 0 对照 `b-control-6000-ema.pt`、`b-control-24000-ema.pt`，另有 `l-12000-ema.pt` | R034、R033、R036 |

CSV 里 `base_sha256` 是起始权重哈希，`expected_file_sha256` 是对应的历史导出文件或参考统计文件哈希。它们均不能用来判定完整断点的哈希。另一种封装即便参数相同也可能有不同的文件哈希。原件若包含所需 EMA，请标记复用，避免两次传输。

- **EVAL-CODE** 记录采样代码、时间参数顺序、中点 h、类别与噪声生成顺序、seed、批次切分、精度、样本数、特征预处理和 FID 版本。对照 [run_pair.py](je_followup/run_pair.py)、[je_probe.py](je_followup/je_probe.py) 与[历史两跳交换](results/je-split-02/cross_hop.csv)。已有的 9K / 24K、h = 0.68 结果可直接复用。
- **VAE、INCEPTION、FID-REF** 先给现有版本和校验信息。包括 VAE 配置与权重、torch-fidelity 的 inception-v3-compat 2048、ADM uint8 评测的 ImageNet-256 参考统计 mu 和 sigma。[参考记录](results/je-split-02/xl-moments.json)中的解码除数是 0.18125，训练端乘数是 0.18215。
- **XL-DATA** 仅列 `train_sdvae_latents_lmdb_256` 的现有版本、条目数、容量、分片索引、数据顺序、预处理及可用范围。历史预期为 1,281,167 条，含 moments、moments_flip、label。不要打包或传输 ImageNet、LMDB 或校准子集。接收方先检查 Mutton2 的已有数据与访问权限。
- **NATIVE-IMF 可选**。若现成台账中有原生 iMF 的 B、L、XL，请另列各起点和后续同一步的在线模型与 EMA 是否成对保存、衰减历史和步数。仅需已有元数据，不补算。

## 3. 回执格式

请在连接源服务器的那台电脑的 Git 工作区中新增以下两份小文件，提交并推回本仓库。先回一台或部分项目也可以。

1. `reproduction/results/mutton2-assets-20270102/status.json`。下方为模板，收到时填写实际值。状态依次可用 `received`、`partial`、`inventory_complete`。盘点完成不代表文件已交付。
2. `reproduction/results/mutton2-assets-20270102/inventory.csv`。复制[模板](MUTTON2-ASSETS-20270102.csv)，保留 ID 和预填字段，在右侧填 host、status、actual_step、logical_filename、bytes、actual_sha256、evidence、components、notes。两台均有或多分片可重复 ID 分行。未知字段留空，禁止把预期值直接抄成实测值。

```json
{
  "task": "MUTTON2-ASSETS-20270102",
  "received_commit": "<包含本单的实际提交号>",
  "received_utc": "<UTC ISO 8601>",
  "status": "received",
  "hosts": {"181": "unchecked", "112": "unchecked"}
}
```

每条记录用 `verified`（已有校验记录与现存文件可对应）、`listed_only`（仅见文件或旧索引，注明依据）、`hash_mismatch`、`missing`（已查范围内未找到）、`no_access` 或 `unknown`。不便核验时写明原因。保留访问限制，不将暂时未找到写成已删除。

## 4. 接收方如何使用这些材料

以下是选取文件的理由，**源端到回传清单和按需交付即结束**。

- 拿到 XL/2 的 6K、24K EMA 和评测资源，就能在 Mutton2 做一步与两步配对比较，同一噪声和类别下分别交换第一跳、第二跳。预设中点 0.12、0.50，先用 seed 19 的 8,192 样本筛查。B/2、L/2 用同一窗口复核。该检验定位变化出现在哪一跳，无法单独证明 β 的因果作用。
- 拿到完整的 XL/2 9K 状态、原代码和可用训练数据，才能在 Mutton2 从同一点分出 β = 0 与 0.1 两支，到 12K。保持数据顺序、随机流、优化器、EMA 和有效 batch 一致。比较 NFE 1 和固定 h = 0.68、0.50 的 NFE 2，正式复核沿用 seed 0 和 50,176 样本。两支前 9K 均已用 β，这一对照只检验后续继续使用 β 的增量影响。
