# CIFAR-10 续训 20 epoch · 16 组实验交接

从 Gsunshine 官方 PyTorch MeanFlow v1 的 CIFAR-10 SongUNet `net_ema1` 出发。每组累计 **20 epochs，15,620 次优化器更新**，有效 batch 64，训练 seed 11。每轮保留并评测同一训练轨迹的 EMA，记录 NFE 1、2 的 FID-50K。各组使用独立的输出目录和训练状态。只启动本表范围内需要补跑的组。

基础提交 `44fbfad3215c7d5fb4375756c8be1e3678f382d6`。  
[现有 A–H 逐轮结果](https://github.com/AnthonyHongXiao/Meanflow/blob/44fbfad/reproduction/results/xt-ten/current.json) · [历史 VT 短训配置和结果](https://github.com/AnthonyHongXiao/Meanflow/blob/44fbfad/reproduction/results/cifar10-posttraining/cifar10-initial-uniform-metrics.json)

## 16 组主表

“最低”取第 1–20 轮中该 NFE 的最低 FID，并注明对应轮次。表里已有的 A–H 数值是已测轮次内的暂时最低值，随正式评测更新。“最末”专指第 20 轮。同一组的两个最低值可以来自不同轮次。

| 组别 | 训练方式 | P(r=t) | 学习率 | λ | 已核验至第几轮 | NFE 1 最低 | NFE 2 最低 | NFE 1 最末 | NFE 2 最末 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| A | MeanFlow + XT Bellman | 0% | `3e-6` 峰值 | 0.1 | 10 | 2.759913（第 8 轮） | 2.064843（第 10 轮） | 待测 | 待测 |
| B | MeanFlow + XT Bellman | 50% | `3e-6` 峰值 | 0.1 | 10 | 2.765221（第 5 轮） | 2.070586（第 6 轮） | 待测 | 待测 |
| C | MeanFlow + XT Bellman | 0% | `3e-6` 峰值 | 0.3 | 10 | 2.760283（第 8 轮） | 2.065463（第 10 轮） | 待测 | 待测 |
| D | MeanFlow + XT Bellman | 50% | `3e-6` 峰值 | 0.3 | 9 | 2.765136（第 5 轮） | 2.069165（第 6 轮） | 待测 | 待测 |
| E | MeanFlow + XT Bellman | 0% | `1e-5` 峰值 | 0.1 | 10 | 2.765123（第 5 轮） | 2.070366（第 8 轮） | 待测 | 待测 |
| F | MeanFlow + XT Bellman | 50% | `1e-5` 峰值 | 0.1 | 10 | 2.767784（第 4 轮） | 2.059656（第 7 轮） | 待测 | 待测 |
| G | MeanFlow + XT Bellman | 0% | `1e-5` 峰值 | 0.3 | 9 | 2.765340（第 5 轮） | 2.070022（第 8 轮） | 待测 | 待测 |
| H | MeanFlow + XT Bellman | 50% | `1e-5` 峰值 | 0.3 | 9 | 2.767896（第 4 轮） | 2.059407（第 7 轮） | 待测 | 待测 |
| VT-1 | MeanFlow + VT Bellman | 25%¹ | `3e-6` 固定 | 0.1 | 0² | 待测 | 待测 | 待测 | 待测 |
| VT-2 | MeanFlow + VT Bellman | 25%¹ | `3e-6` 固定 | 0.3 | 0² | 待测 | 待测 | 待测 | 待测 |
| VT-3 | MeanFlow + VT Bellman | 25%¹ | `1e-5` 固定 | 0.1 | 0 | 待测 | 待测 | 待测 | 待测 |
| VT-4 | MeanFlow + VT Bellman | 25%¹ | `1e-5` 固定 | 0.2 | 0 | 待测 | 待测 | 待测 | 待测 |
| iMF-B | iMF 式主损失 + XT Bellman | 50% | `3e-6` 峰值 | 0.1 | 0 | 待测 | 待测 | 待测 | 待测 |
| iMF-D | iMF 式主损失 + XT Bellman | 50% | `3e-6` 峰值 | 0.3 | 0 | 待测 | 待测 | 待测 | 待测 |
| iMF-F | iMF 式主损失 + XT Bellman | 50% | `1e-5` 峰值 | 0.1 | 0 | 待测 | 待测 | 待测 | 待测 |
| iMF-H | iMF 式主损失 + XT Bellman | 50% | `1e-5` 峰值 | 0.3 | 0 | 待测 | 待测 | 待测 | 待测 |

¹ 历史 VT 的配置存档未单列 \(P\)。复现脚本沿用官方参数 \(\Pr(r\ne t)=0.75\)，对应表中的 25%。先核对服务器的实际训练参数和 checkpoint 元数据。两条新 VT 暂沿用同样的 \(P\) 和固定学习率方案。  
² VT-1、VT-2 有 1,500 步的历史 FID，使用 seed 0 和均匀路径。本表的完成轮数按统一评测口径计算。历史 128 轮 VT 是另一条轨迹，峰值 LR `1e-5`、\(\lambda=0.5\)，见[逐轮档案](https://github.com/AnthonyHongXiao/Meanflow/blob/44fbfad/reproduction/results/cifar10-posttraining/metrics/cifar-gsunshine-128epochs-lr1e-5/epoch-metrics.csv)。

## 训练与评测

- **A–H** 从各自已有的完整状态继续到第 20 轮，沿用原来的预热、余弦学习率日程和种子。核对已保存的训练步数和最后一次完整评测，补齐缺失评测。
- **VT-1、VT-2** 延长原来两条 1,500 步固定 LR 短训。检查原始模型、EMA、优化器、步数和随机状态是否齐全。若只有 EMA，按原配置从官方权重重放，保留第 1 轮权重并继续到 20 轮。若可续训但缺少第 1 轮 checkpoint，从相同初始条件复跑该轮以补评。
- **VT-3、VT-4** 从同一份官方权重分别独立起训。保持历史 VT 的模型、EMA、batch、采样率和优化器设置，固定 LR `1e-5`，分别使用 \(\lambda=0.1,0.2\)。
- **iMF-B、iMF-D、iMF-F、iMF-H** 分别与 B、D、F、H 配对。都从同一份官方 MeanFlow 权重起训，沿用对应 XT 组的训练和 Bellman 配置。主损失换成 iMF 式目标，把共享模型在 \(r=t\) 的速度预测用作 JVP 切向。Bellman 项保持 XT 的状态空间两跳一致性误差。
- **FID-50K** 对完整 CIFAR-10 训练集计算，每次生成 50,000 张。一步走 `1 → 0`，初始标准差为 1。两步沿用 A–H 的逐权重 Geometric Rollout 筛选流程，seed 1319 用 4,096 张初筛，seed 1601 用 16,384 张复排，锁定后用 seed 67 正式评测。记录每轮的 NFE、checkpoint、路径、初始标准差、seed 和 FID。需要直接归因时可核对共用路径下的结果。
- 每个检查点都保留同一权重的一步、两步读数。第 20 轮完成后更新四个主表结果列和最低值对应轮次。保存原始逐轮指标、实际启动配置和曲线，发到 GitHub 的实验汇总中。

## GitHub 交接

把本文件保存为仓库的 `reproduction/CIFAR10-20E-HANDOFF.md`，提交到两台电脑共享的 `main`。在连接训练服务器的电脑上，开始下一批任务前和推送结果前都检查远程版本：

```bash
git fetch origin
git show origin/main:reproduction/CIFAR10-20E-HANDOFF.md
```

这两条命令可以直接读取远程版本。推送前如本地分支落后，先查看工作区状态，再合入远程提交；已有本地提交时按当前仓库的协作方式处理。保留双方的实验记录。另一个 ChatGPT 会话需要被明确指派这份任务，或配置定期读取。把文件提交到 GitHub 不会启动服务器上的实验。
