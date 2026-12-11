# MeanFlow CIFAR‑10 采样时间网格

训练与评估入口复用 Gsunshine PyTorch v1 EMA1 的复现包。运行前先按 [handoff](../../EXPERIMENT_HANDOFF.md) 准备官方权重及数据，并在 `reproduction` 中执行下列命令。

~~~bash
export PYTHONPATH="$PWD"
study=results/cifar10-posttraining
python "$study/arm.py" run --lr 2e-7 --weight 0.01 --steps 6000 --nfe 1 --output runs/cifar-6k
python "$study/arm.py" run --lr 2e-7 --weight 0 --steps 6000 --nfe 1 --output runs/cifar-6k
for nfe in 2 4 6 8 10; do
  python "$study/sampler.py" --nfe "$nfe" --output runs/cifar-sampler --final 50000
done
~~~

比较固定 NFE 的均匀网格、三类几何候选和由实际 rollout 的 FID 选出的时间网格。曲率候选在轨迹转向较快处增加节点。多尺度像素特征缺陷候选根据直接一步与两次半步之间的差异分配节点。切片 Wasserstein 候选用 64 个随机一维投影的排序距离估计相邻采样时刻边际的变化。几何估计只用于离线提出网格。正式采样使用与均匀基线相同的模型调用次数。

rollout 搜索从规则变形、几何候选和均匀网格出发。在各 NFE 自己的候选空间中局部细化，先用 2,048 张共同噪声样本筛选，再用不同种子的 8,192 张样本选网格，最后用固定的独立种子做 FID‑50K。比较不同续训配置时固定网格，避免把为每个模型额外搜索带来的收益计入训练损失。

方法参考 [Align Your Steps，ICML 2024](https://proceedings.mlr.press/v235/sabour24a.html)、[Score-Optimal Diffusion Schedules，NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c34057f0cfb685eadf7d8d7cc99f734a-Abstract-Conference.html)、[LD3，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/750046157471c56235a781f2eff6e226-Paper-Conference.pdf) 和 [Fisher–Rao pullback，AISTATS 2022](https://proceedings.mlr.press/v151/arvanitidis22b.html)。这些工作提供时间步优化和几何度量的设计参考。这里测试的是适配 MeanFlow 有限区间映射的候选网格。

## NFE 2 的独立 FID‑50K

在冻结的 Gsunshine 官方 EMA1 上，以下五组使用同一采样 Seed 0 和同一个 CIFAR‑10 训练参考集。该种子未用于时间点筛选。

| 方法 | 中间点 | FID‑50K |
|---|---:|---:|
| 均匀采样 | 0.5 | 2.843858 |
| 曲率 | 0.760658 | 5.801379 |
| 多尺度特征缺陷 | 0.846254 | 5.078895 |
| 切片 Wasserstein | 0.442688 | 2.645808 |
| Rollout 所选 | 0.165 | 2.491018 |

[原始测量与时间网格](cifar10-release-nfe2-sampler-metrics.json)

## NFE 4 的独立 FID‑50K

同一 release、参考集和采样种子下，均匀网格为 **5.0949**，rollout 选出的网格为 **2.5053**。选中的时间节点为 `1, 0.378512, 0.176777, 0.03125, 0`。

[原始测量与时间网格](cifar10-release-nfe4-sampler-metrics.json)

## 6K 多步消融首轮筛选

每组使用 4,096 张生成图、完整的 50,000 张训练参考图和采样 Seed 202。同一 NFE 下，各组共享时间网格。此表仅用于选择后续验证配置。

| LR | λ | NFE 2 | NFE 4 | NFE 6 | NFE 8 | NFE 10 |
|---:|---:|---:|---:|---:|---:|---:|
| 2e-7 | 0 | 8.4228 | 8.2887 | 8.5895 | 8.5000 | 8.4869 |
| 2e-7 | 0.01 | 8.4232 | 8.2890 | 8.5888 | 8.4979 | 8.4860 |
| 1e-6 | 0 | 8.6106 | 8.3851 | 8.7304 | 8.4929 | 8.4743 |
| 1e-6 | 0.5 | 8.6313 | 8.3879 | 8.7458 | 8.5009 | 8.4839 |
| 1e-6 | 0.8 | 8.6382 | 8.3940 | 8.7546 | 8.5052 | 8.4920 |
| 1e-6 | 1 | 8.6484 | 8.3940 | 8.7673 | 8.5130 | 8.4966 |

按五个 NFE 的名次汇总，在 `LR=1e-6` 下顺序为 λ=0、0.5、0.8、1。下一轮围绕较低 λ 细化，并加测 `3e-7` 和 `3e-6` 的配对对照。入选组合再做独立 FID‑50K。

[首轮原始数据和后续参数](cifar10-6k-multistep-first-screen.json)
