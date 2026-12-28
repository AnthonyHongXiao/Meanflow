# MeanFlow 的 Bellman 后训练 · 研究报告 01

[下载正式 PDF](report.pdf) · [TeX 源文件](report.tex) · [实验数据](data/) · [图片](figures/) · [表格](tables/) · [JE 复核记录](../../results/je-split-02/)

报告按同一权重、同一中点和同一评测协议分层比较。图表对应 2026 年 12 月 28 日的评测快照。正在续训的分支只纳入已完成计分的记录。正文将公开论文结果、发布权重实测和后训练结果分开。

## 快速定位

第 2–4 页列出实际训练公式和配置。第 5–7 页为 CIFAR-10，第 8–13 页为 ImageNet-256。第 14–21 页对照固定路径、交换权重、JE 与特征矩。第 22 页复核采样中点，第 23 页给出评测协议与来源。

## 数据范围

- [training_recipes.csv](data/training_recipes.csv) 按模型和主项给出 9 份训练设置，包括完整起点 SHA-256、Adam 参数、损失归一化、引导系数与时间分布。每组学习率、辅助系数和对角概率见下列逐次计分文件及正文第 4 页。

- `cifar.csv` 包括消融、有效批量和相应起点。批量比较按看过的样本轮次对齐。
- `cifar_long.csv` 保存长训候选的历史路径、几何路径和留出种子。训练轮次按 NFE 选择。
- `starts.csv` 保存 ImageNet 的本地发布起点。与后训练使用的时间网格可能不同。
- `imagenet.csv` 保存各独立分支的正式 FID。两步中点由 h 给出。B/2 固定 0.36 的比较专用 fixed_h036_fid2 列。
- `b2_fixed.csv` 是全程 XT 且同一时间网格的 B/2 多步数据。剔除了训练中切换参数化的分支。
- `xl_cross.csv` 保存 XL/2 第一跳和第二跳独立换权重的四个单元。跨时点的 FID 差与交叉效应在各自的噪声流内计算。
- [JE-SPLIT-02](../../results/je-split-02/) 保存按样本配对的 JE 统计、诊断数据、脚本和检查点哈希。特征与图像探针和正式 FID 属于不同实验。表格内空缺没有用其他路径填补。

## 构建

仓库已提交图和表，直接在此文件夹运行 `tectonic report.tex` 即可生成 PDF。也可以使用带 Fandol 字体的 XeLaTeX 编译两次。

需要从原始统计重新生成图表时，在仓库根目录依次运行以下命令。使用 Python 3.10+ 和 Matplotlib，无需 CUDA 或模型文件。

```sh
python reproduction/results/je-split-02/analyze.py
python reproduction/reports/01-bellman-posttraining/build.py
cd reproduction/reports/01-bellman-posttraining
tectonic report.tex
```

论文对照与部分归纳表直接写在 TeX 中。报告中小数均从未舍入的数值分别计算。这里的 CSV、生成的表格和矢量 PDF 一起维护。
