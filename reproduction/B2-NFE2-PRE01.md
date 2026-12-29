# B2-NFE2-PRE01 · 181 上的两步采样实验

**在新增后训练之前做完本单。** 只用项目获配的物理 GPU 0 和 3，保留其余四卡的作业。收到后立即在[主任务](POSTTRAIN-T12-01.md)的 status.json 回传这个子任务号、接收的 commit、UTC、两卡 UUID、现有任务和准备状态。即使已经认领 POSTTRAIN-T12-01，也要单独检查 PRE01。若旧排程已经开始，先核实进度，按原任务的可恢复检查点安全交接。不能终止其他作业或丢失已有训练进度。

## 目标与预算

在 ImageNet-256 ZhuYu SiT-B/2 上找出同样 NFE=2 时对 β-Flow 最有利的 **生成 seed 与路径**。固定 XT、P=75%、训练 seed 137、LR 3e-6、第 72,000 步的原损失续训 EMA 和 β=0.1 续训 EMA。每组两边用同一张卡、同一批初始噪声与类别、同样的 1 → h → 0 和 FID-50k。以未截断的 Δ = FID(β=0.1) − FID(β=0) 排序，Δ < 0 为该组 β 胜。另保留 β 自身绝对 FID 最低的组合。

1. [已有 21 组](results/B2-sampler-benchmark/verified-2-4-20261218.json) 只读复用。7 条路径 × 3 个 seed 中仅 seed 1、h=0.42 获胜，Δ 约 −0.004168。该路径三种子平均 Δ 约 +0.004825。
2. **新增 8 组筛选。** 在已有 h=0.42、0.43 附近，补 h=0.41、0.44 各配 0、1、2。另在 h=0.42 补 seed 3、4。合计 29 组，保存全体结果，按最小 Δ 选择一个组合，平手依次取更低的 β FID、更小 seed、更小 h。筛选结束写入 selection.json，锁定 h。
3. **新增 2 组复核。** 在锁定的 h 上使用独立生成 seed 41001 和 41002。逐个回传 FID 和 Δ，另报两者均值与胜数。只检验路径能否跨生成 seed 保留优势。训练随机性未复核。无论输赢均到此停止。
4. 新增共 10 对、每卡 5 对，每模型每对 50,000 张。第一对完成后按实测吞吐更新 ETA。两张卡各自串行配对，两卡并行。总共生成 100 万张，在线提取特征，不保存图片。不做 NFE=1/4/6，不重训。

最低 Δ 属于筛选结果。保留原 B40 主终点 P=0、200,160 步、seed 0、h=0.36，不能用本单的 72k 结果替换。CIFAR Table 9 不动。

## 181 执行

使用上一次 B/2 评测的 Python 环境和 runs 根目录 R。先核对项目分配、nvidia-smi 和调度器映射。下列命令仅在获配 0、3 且可按物理 UUID 绑定时使用。若有调度器限制，按分配启动。R 的同级 source 应能导入 sit 和 evaluate_paired_multinfe。检查 R 下 imagenet-b2-ablation-72k-20261216/protocol.json 及其指定的 VAE 与 ADM 统计。

~~~bash
# 在 GitHub 工作树的 reproduction 目录运行，R 为此前 181 上实际使用的 runs 绝对路径
set -eu
test -d "$R/imagenet-b2-ablation-72k-20261216"
python b2_nfe2_screen.py
gpu0=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
gpu3=$(nvidia-smi -i 3 --query-gpu=uuid --format=csv,noheader)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES="$gpu0,$gpu3" python -u b2_nfe2_screen.py --runs "$R"
~~~

[脚本](b2_nfe2_screen.py) 优先查 R/imagenet-b2-bellman-sampler-20261216 下的 mf72.pt、bf72.pt，再查 72k 消融目录对应的完整检查点。若文件已移位，可用 MF72、BF72 环境变量指定原文件。SHA-256 必须与历史记录一致。不要直接调用旧队列。脚本复制原评测代码到独立的 R/b2-nfe2-pre01 目录，复用原生 EMA 加载和采样器，保留 BF16、batch 64、解码除以 0.18125、GPU RNG 初值为 seed × 1,000,003。中断可用原命令续接。

## 回传与交接

- 启动即回传 running、两个进程 PID、GPU UUID、ETA。分卡进度见 R/b2-nfe2-pre01/gpu0 和 gpu3 的 progress.json。预取后训练文件可与评测并行。
- 把 R/b2-nfe2-pre01 下的 selection.json 和 holdout.json 原样推到 reproduction/results/posttrain-t12-01/b2-nfe2-pre01/，在上一级 status.json 记录 completed 和交接时间。不要提交权重、缓存或私有路径。
- 找不到权重时先找原备份。确实不可恢复或不能安全使用指定 GPU 时回传 blocked 和具体原因，保留本单，不能记成完成或拿其他时点代替。其他四卡照常运行。
- 完成后立即按[主任务的排程](POSTTRAIN-T12-01.md)交接，GPU 0 接 B40，GPU 3 接 C-MF 与后续缺口。无须等发起端回复。
