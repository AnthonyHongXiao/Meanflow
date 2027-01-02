# MeanFlow / Bellman 实验交接

> **请交付 [MUTTON2-DELIVERY-20270102](MUTTON2-DELIVERY-20270102.md)**。首轮[盘点](results/mutton2-assets-20270102/status.json)已完成。请从 181 经私有通道交付 R041、R040 的 XL/2 EMA 和同名 JSON，GitHub 只回传脱敏进度。112 无需操作。两台源服务器均不运行实验，不改队列。

> 既往单 [I-XL-EVAL-20270101](I-XL-EVAL-20270101.md) 的状态见[进度记录](results/posttrain-t12-01/status.json)。本次交接不触发旧任务。

> 历史交接 [RECONNECT-20261229](RECONNECT-20261229.md) 的清理安排已暂停。仍遵守 [RETENTION-20261230](RETENTION-20261230.md) 的证据保留要求。

> [JE-SPLIT-02 的执行单](je_followup/PLAN.md) 和 [12 月训练端任务](FOLLOWUP-20261224.md) 用于查阅旧协议。下文保留首次搭建环境和历史实验的说明。

在另一台电脑上按本文准备、运行并记录实验。先做 CIFAR‑10 消融和 ImageNet Table 2 的 uniform 对照，然后再尝试 CoTJ。本文的已测分数来自旧档案，下面的命令会生成新的结果。

## 准备

使用带 NVIDIA GPU 的 Linux 机器和 Python 3.11。预训练权重按来源下载并校验 SHA‑256。ImageNet 训练使用已获得的 ImageNet‑1K 全训练集，格式为 `train/<WNID>/<image>`。Zhu Yu L/2 也支持已有的 Zhu Yu VAE moments LMDB。只测 release FID 不需要 ImageNet 原图。

~~~bash
git clone https://github.com/AnthonyHongXiao/Meanflow.git
cd Meanflow/reproduction
python3.11 -m venv .venv
source .venv/bin/activate
# 先按本机驱动安装匹配的 CUDA 版 torch 和 torchvision；推荐 PyTorch 2.7.1 或更新版本。
python -m pip install -r requirements.txt
python -m pytest -q tests
~~~

`configs/assets.json` 列出所需原始 checkpoint、FID 统计、VAE、来源与校验值。可以事先将同一文件放到 `assets/`。`fetch_assets.py` 也支持 `--assets` 和 `--upstream`。输出默认写到 `runs/`。

## 实验 1 · CIFAR‑10 消融与 Table 3

起点固定为 **Gsunshine 作者的 PyTorch v1 CIFAR‑10 `net_ema1`**。用同一个 release、数据、增强序列、Adam、EMA、训练种子和采样种子比较不同配置。每个学习率都做一组 `meanflow after meanflow`，即 $\lambda=0$。其余是 `bellman after meanflow`，使用

$$
L=L_{\rm MF}+\lambda\,\mathbb E\!\left[\mathbf1_{t-r\ge 0.05}
\operatorname{mean}\|u_\theta(x_t,r,t)-\operatorname{sg}(u_{\rm two})\|^2\right].
$$

设 $m\in[r,t]$，$S_\theta(x_t,r,t)=x_t-(t-r)u_\theta(x_t,r,t)$。老师用在线网络无梯度地计算 $S_\theta(S_\theta(x_t,m,t),r,m)$。

- **Velocity** 用两段按跨度加权的平均速度，直接计算 $u-u_{\rm two}$。
- **$x_t$** 在 `parameterization.py` 中显式构造两张端点图，再计算 $(S_{\rm two}-S_{\rm direct})/(t-r)$。仍然保留作者原本的 velocity JVP 主损失，包括 $t=r$ 的训练样本。两组共用 release 的网络权重，归一化之后比较相同的目标。这类 checkpoint 兼容的端点重写在精确算术下损失和梯度相等，因此预期表现接近。
- 如果 $x_t$ 明显更差，先冻结同一 checkpoint、同一 batch、同一噪声、同一 $r,m,t$ 做 `audit`。逐项排查时间符号和广播、CIFAR 的输入 $(t,t-r)$、$t=r$ 和短跨度遮罩、状态归一化、老师的 stop-gradient、端点减法精度，以及每一步是否重复乘了跨度。通过数值一致性之后再比较种子间的 FID。若后续换成独立状态 head，应单独记录架构及初始化差异。

**28 个训练配置**，与原论文 Table 1 的 27 条报告结果规模相近。10 个过去用过的 $(\mathrm{LR},\lambda)$ 配对和 2 个新增配对各做 velocity / $x_t$ 两组，另加 4 个学习率各自的对照。过去的配对来自多个 dataset/版本，本次全部从 Gsunshine 的同一权重重跑。

| 学习率 | 过去用过的 $\lambda$ | 新增 $\lambda$ | 同学习率对照 |
| ---: | --- | --- | --- |
| $3\times10^{-7}$ | 1 | — | 0 |
| $5\times10^{-7}$ | 0.1, 0.3 | — | 0 |
| $1\times10^{-6}$ | 0.1, 0.3, 1, 3 | 0.03 | 0 |
| $3\times10^{-6}$ | 0.1, 0.3, 1 | 3 | 0 |

默认全组后训练 **1,500 optimizer steps**、batch 64、训练种子 11。统一评估 **NFE 1、2、4**，严格 50,000 张生成图和 50,000 张 CIFAR‑10 训练参考图。复测重点组时可用 `--steps 400`、`--steps 1200` 或 `--steps 3000` 和 `--train-seed` 设置独立实验。在相同预算、LR、种子下成对重测对照。作者权重以论文 Table 3 的 2.92 为参照，旧的 PyTorch v1 复测为 2.8286。

~~~bash
python fetch_assets.py cifar
python cifar10.py audit
python cifar10.py baseline
python cifar10.py plan
# 只跑指定配置可用重复的 --arm 参数。可在不同 GPU 上运行不同组。
python cifar10.py run --arm meanflow_lr1e-06 --arm velocity_lr1e-06_w0.1 --arm x_t_lr1e-06_w0.1
# 跑完剩余各组。已完成的同配置结果会复用。
python cifar10.py run
python report.py cifar --output runs/reports/cifar10
~~~

交付 CIFAR 主表每组 NFE 1/2/4 的 FID、每项减去同学习率对照的 $\Delta$FID、训练用时、参数化诊断。Table 3 的主比较使用 NFE 1 列。保留多步结果和每组原始 JSON。

## 实验 2 · ImageNet‑256 Table 2，uniform

**B/2 已经做完。** 使用归档 B/2 的数据和图表。新跑 **L/2（Zhu Yu）**、**XL/2（Snap Research 的 MeanFlow-XL/2-cfg）**。XL/2 使用 Snap 原版 MeanFlow checkpoint，带发布时的 VAE 和 latent normalization。

先对 release 做 50,000 样本的统一路径测量。记录相对论文的差值，允许独立复现权重在相同评估下略高或略低。论文和 archive 的数值如下。

| 来源 | NFE | 论文目标 | 旧档案 uniform FID |
| --- | ---: | ---: | ---: |
| Zhu Yu L/2 | 1 | 3.84 | 3.9631 |
| Snap XL/2 | 1 | 3.43 | 3.6005 |
| Snap XL/2 | 2 | 2.93 | 2.5850 |

Snap 上游报告 3.47 和 2.46。旧档案已达到 Snap 两步目标，一步尚高于论文 3.43。这台电脑要重新记录三项。论文的 M/2 与 XL/2+ 条目保留论文参照，当前任务的可运行新训练行是 L/2 和 Snap XL/2。

~~~bash
python -m pip install -r requirements-snap.txt
python fetch_assets.py l2 xl2
python -m imagenet.table2 baseline --model zhu-l2 --nfe 1
python -m imagenet.table2 baseline --model snap-xl2 --nfe 1 2
~~~

确认三份 JSON 都有 50,000 张、原始 release 的 hash、实际 NFE、FID 与论文差值。后续采用 **B/2 Arm 1** 的 velocity 损失，LR $3\times10^{-6}$、$\lambda=0.1$、有效 batch 256、BF16，6k / 12k / 24k 各保存 EMA。Zhu 和 Snap 各用自己原生的模型接口及 VAE 坐标，训练使用 B/2 Arm 1 的 JVP/CFG 损失配方。若显存有限，将 microbatch 从 8 改成 4 或 2，脚本会自动补齐梯度累积到 256。单独记录吞吐与 GPU 型号。

~~~bash
# 改为这台机实际的 ImageNet-1K train 路径。两组可以分到不同显卡。
IMAGENET_TRAIN=/path/to/imagenet/train
CUDA_VISIBLE_DEVICES=0 python -m imagenet.table2 train --model zhu-l2 --data "$IMAGENET_TRAIN"
CUDA_VISIBLE_DEVICES=1 python -m imagenet.table2 train --model snap-xl2 --data "$IMAGENET_TRAIN"

# 补齐 release 的 uniform 多步列，再对相同模型的 6k / 12k / 24k 评估。
for model in zhu-l2 snap-xl2; do
  python -m imagenet.table2 baseline --model "$model" --nfe 1 2 4 6 10
  for gate in 006000 012000 024000; do
    python -m imagenet.table2 eval --model "$model" \
      --checkpoint "runs/imagenet/$model/arm1/ema_$gate.pt" --nfe 1 2 4 6 10
  done
done
python report.py imagenet --output runs/reports/imagenet
~~~

如果 Zhu 有原实验的 `train_sdvae_latents_lmdb_256`，可将 `--data` 指向该 LMDB 并添加 `--latent-lmdb`，跑法更接近 B/2。Snap 仍用 raw train 文件夹经自己的 encoder。两个 GPU 命令可按可见卡数改为顺序在同一张卡上运行。训练会先检查上述 release FID 文件；出现差值只记录，允许同一 release 的 Arm 1 训练继续。保存 EMA、日志、JSON、uniform 表和对应图。

## 实验 3 · CoTJ 采样和信息几何，最后执行

先冻结实验 1/2 的模型、uniform 结果和评估种子。在独立校准数据上估计 edge weights。CIFAR 用 test split 进行时间路径校准，ImageNet 用 ImageFolder 组织的 val split；FID 参考继续沿用前两项。

~~~bash
# 举例，对完成的 Gsunshine CIFAR Arm 进行 endpoint / marginal / revised 校准。
ARM=velocity_lr1e-06_w0.1
CKPT="runs/cifar10/train_seed11/budget_1500/$ARM/ema.pt"
python -m cotj.calibrate --model cifar --checkpoint "$CKPT" --data data/cifar10 \
  --output runs/cifar10/plan.json
python cifar10.py eval --arm "$ARM" --schedule runs/cifar10/plan.json --method revised

# 对 L/2 的示例。Snap 更换 --model 和对应 checkpoint 即可。
IMAGENET_VAL=/path/to/imagenet/val
CKPT=runs/imagenet/zhu-l2/arm1/ema_024000.pt
python -m cotj.calibrate --model zhu-l2 --checkpoint "$CKPT" --data "$IMAGENET_VAL" \
  --output runs/imagenet/l2_cotj_plan.json
python -m imagenet.table2 eval --model zhu-l2 --checkpoint "$CKPT" --nfe 1 2 4 6 10 \
  --schedule runs/imagenet/l2_cotj_plan.json --method revised
~~~

将 `--method` 改为 `endpoint` 或 `marginal` 可复测已有算法。所有版本用各自冻结的校准路径，同预算比较 uniform。保存确认种子、实际调用次数、时间节点、各边权重及最终 FID。先做一次样本数较小的 smoke test，文件名内标记样本数；最终结果用 50k。

信息几何研究考虑把两跳缺陷 $d=\hat x_r^{\rm direct}-\hat x_r^{\rm two}$ 放进局部 pullback metric。一个可证伪的候选权重是

$$
 W_G(t,r)=\mathbb E_{\rm cal}\big[\|J_{\phi\circ D}(\hat x_r^{\rm two})d\|^2+\epsilon\|d\|^2\big].
$$

$D$ 为固定 decoder，$\phi$ 是事先冻结的表示，$\epsilon>0$ 使度量稳定。它是一种局部二次近似，可用 JVP 计算。它度量直接跳和半步组合之间的局部失配，完整路径用固定步数最短路。若要称为 Fisher 信息度量，先明确定义 decoder 的概率模型 $p(y\mid x)$，通过 $G(x)=\mathbb E[\nabla_x\log p(y\mid x)\nabla_x\log p(y\mid x)^\top]$ 推导对应长度或能量。分析该权重与最终 FID 的秩相关，对照 Euclidean $G=I$、原 CoTJ、revised marginal 和 uniform。用独立评估种子确认，记录离线校准成本。这项理论与试验排在 uniform 表之后。

[MeanFlow 论文 Tables 1–3](https://arxiv.org/pdf/2505.13447) · [CoTJ 论文](https://arxiv.org/abs/2603.14704) · [Fisher–Rao pullback 参考](https://proceedings.mlr.press/v151/arvanitidis22b.html)
