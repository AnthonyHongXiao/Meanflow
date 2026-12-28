# 已测的选点函数

本目录保留 2026-12-25 冻结权重试验使用的数值核心。运行 `python3 -B -m pytest -q -p no:cacheprovider`，无需下载模型即可检查估计量、矩阵公式、方向导数、两步调用次数及 BOSS 的两段代价。

所有模型均需提供原生平均速度 `net(x,r,t,y=labels)`。离线校准使用独立样本、冻结模型、FP32 和未融合的注意力，并保留对输入的求导能力。两个 JSON 只适用于其中 SHA-256 一致的对应 EMA。不要把旧 6K 的时间表当作新 iMF-XT 权重的实测最优值。

| 文件 | 作用 |
|---|---|
| [qc_meanflow_sampler.py](qc_meanflow_sampler.py) | 对角速度场的无迹对称应变。用真实数据和噪声插值校准 |
| [qcb.py](qcb.py) | 将局部的一步对两个半步之差，沿参考轨迹传至终点。每样本独立随机方向 |
| [geometry.py](geometry.py) | 统一 8 维投影下的终点位移、Gaussian Wasserstein-2 和 Fisher–Rao 切向量度 |
| [sampler.py](sampler.py) | 从投影校准表恢复选点及执行两步生成 |
| [boss2.py](boss2.py) | 在两步预算下对比 Euler 原法和原生区间映射的选点，未包含重新训练 |
| [原仓库选点实现](../../results/B2-144K/geometric/paths.py) | Geometric Rollout 对照 |

例如在本目录，`from sampler import time_grid` 后调用 `time_grid("bellman_6k/frozen.json", "FR")`，然后用 `two_step` 执行。BOSS 模式 `euler` 只调用对角速度，`native` 按目标区间调用。校准的时间和网络评估次数需要单列。详见[逐种子记录](../pilot/paired_fid.csv)及[比较报告](../reports/B2-Sampler-Comparison.pdf)。
