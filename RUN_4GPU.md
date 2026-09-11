# Bellman-max：四张 H100、12 组微调实验

## 1. 实验内容

只训练当前 `meanflow/loss.py` 的 Bellman-max 版本，不运行旧 Bellman 1/2/3，
也不额外训练 MeanFlow baseline。训练前的初始 FID 验收只做评测。

| learning rate \ weight | 0.003 | 0.01 | 0.03 | 0.1 |
|---|---|---|---|---|
| 1e-5 | 运行 | 运行：包含老师的配置线索 | 运行 | 运行 |
| 3e-5 | 运行 | 运行 | 运行 | 运行 |
| 6e-5 | 运行 | 运行 | 运行 | 运行 |

- 四张 GPU **共同训练一组**，12 组按上表逐行顺序运行，不是每卡各跑一组。
- 每卡 batch 32，总 batch 128；固定训练 seed 11。
- 每组从同一个官方 checkpoint 的 `net_ema1` 重新初始化，微调 4,000 step。
- 新建 Adam；恒定学习率、无 warmup；不继承原预训练优化器或 scheduler。
- 每 2,000 step 保存一次，包括最终 4,000 step；每 50 step 记录损失。
- 每组最终都用 EMA 0.99995、1 NFE、固定评测 seed 0、恰好 50,000 张生成图评测。
- 评测每卡 batch 128；真实参考为完整 CIFAR-10 train 50,000 张，无重复填充。
- 相同的图像归一化、量化和 Inception 实现用于初始验收及所有 12 组。
- 默认不启用 GPU 编译，便于直接核查；可在服务器验证后用 `--compile` 启用。

老师截图明确显示 lr=1e-5、step=4000、EMA=0.99995 和最终 FID=2.7789487。
weight≈0.01 是通过 `(loss-main_loss)/relax_loss` **反推**的，不是截图直接列出的参数。
旧实验的 lr=6e-5 用于确定搜索范围；旧 weight=5/7.5 对应不同目标与尺度，未直接沿用。
这不是对老师全部训练配置的精确复现；其 seed、初始化方式和是否取 max 并未完全确认。

## 2. 初始化验收：先验证约 2.8，再开始训练

下载地址和权重选择均来自作者的 [demo.ipynb](https://github.com/Gsunshine/py-meanflow/blob/main/meanflow/demo.ipynb)：

- 下载 Google Drive 文件 `1Ev9aZdt7hNVkOfaTQ7rrLAqs3jA_vnvj`。
- 只选择 `net_ema1.*`，严格匹配全部网络参数；缺少该分支或尺寸不匹配就报错，绝不自动改用 `net`。
- 将选中的权重复制给当前网络以及新的 EMA，训练步数和优化器从零开始。
- 先运行一次四卡、50k、1-NFE 初始评测。**FID 必须有限且 <2.9**，否则整个 sweep 停止。
- 记录 checkpoint SHA-256、源码指纹、依赖版本、配置和实际计数；每组启动前再次核对 checkpoint 未改变。

作者报告约 2.80，不能在未运行评测前保证每次恰好 2.8。这里保证的是：
初始权重和评测协议显式可查，验收不通过就不消耗 12 组训练预算。
若初始 FID 为 5.x，不要放宽阈值继续跑；先检查 `initial_fid/stdout.log` 和初始化来源。

## 3. 在另一台 Linux/H100 机器上运行

新版本在 `bellman-max-4gpu` 分支。旧 `main` 保留旧实验与结果。

```bash
git clone --branch bellman-max-4gpu https://github.com/AnthonyHongXiao/Meanflow.git Meanflow-bellman-max
cd Meanflow-bellman-max
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-experiment.txt
```

CUDA wheel 安装组合见 [PyTorch 官方旧版本安装页](https://pytorch.org/get-started/previous-versions/)。
请先确认服务器驱动支持所选 CUDA wheel；如需改用官方 CUDA 11.8/12.8 构建，12 组必须使用同一环境。

先看计划，不下载、不训练：

```bash
python meanflow/scripts/run_bellman_sweep.py --dry_run
```

实际启动（会自动下载 checkpoint、准备数据、验收初始 FID，然后顺序训练）：

```bash
python meanflow/scripts/run_bellman_sweep.py --gpus 0,1,2,3
```

如果已有**同一个官方 checkpoint** 和 CIFAR 数据，可指定路径：

```bash
python meanflow/scripts/run_bellman_sweep.py \
  --gpus 0,1,2,3 \
  --checkpoint /your/path/official_model.pth \
  --data_path /your/path/cifar10 \
  --output_root /your/path/bellman_max_results
```

远端 Google Drive 如限流，先手动下载作者链接的文件，再通过 `--checkpoint` 指定。
只有官方格式的可信 checkpoint 才应交给 PyTorch 加载。
训练输出很大，checkpoint 不会上传 Git；请给结果目录预留足够磁盘空间。
可以在 tmux 等持久终端中运行，脚本本身在前台等待所有任务结束。

## 4. 中断后继续

使用原命令、原路径，并加 `--resume`：

```bash
python meanflow/scripts/run_bellman_sweep.py --gpus 0,1,2,3 --resume
```

脚本只复用通过协议检查的初始验收和已完成结果；未完成组从本组的 `checkpoint-last.pth` 继续。
原优化器、scheduler、EMA、step 和 epoch 内 batch 位置都会恢复。
更改源码、配置、初始 checkpoint 或关键依赖后，需使用新的输出目录，不混入旧 sweep。
GPU 浮点运算不承诺跨硬件位级一致；训练随机流及数据顺序按固定 seed/epoch/step 重建。

## 5. 输出与代码位置

默认输出目录：`experiments/runs/bellman_max_4gpu/`。

- `manifest.json`：配置、checkpoint 来源/SHA-256、源码和依赖版本。
- `initial_fid/metrics.json`：未经微调的初始模型验收结果。
- `lr..._w..._s11/stdout.log`：各组完整日志。
- `lr..._w..._s11/train_metrics.jsonl`：总损失、main、原始 relax、加权 relax、激活比例和实际 lr。
- `lr..._w..._s11/checkpoint-step0002000.pth`、`checkpoint-step0004000.pth`：两个保存点。
- `lr..._w..._s11/metrics.json`：最终 FID 与实际评测计数。
- `summary.json`：按 FID 排序，列出相对初始模型的变化。

`loss.py` 仍只实现 MeanFlow 主损失 + `max` 速度误差线性 hinge。
四卡时同步有效像素数，并补偿梯度平均的因子，避免各卡有效样本数不同时改变目标。
`train_loop.py` 负责更新、分项日志和保存；`eval_loop.py` 负责固定噪声/精确计数；
`load_and_save.py` 将初始化和断点续训分开；网格参数集中在 `experiments/bellman_max_4gpu.json`。

旧 state 参数化、图搜索和修改前的训练代码保留在 `archive/pre_sweep_20260911/`，不参与运行。
上游的 v0/v1 从零训练脚本仅保留为出处参考，不被 sweep 调用。

## 6. 验证范围与结果解释

```bash
PYTHONPATH=meanflow:meanflow/tests python -m unittest discover -s meanflow/tests -v
```

本机已检查基础公式/梯度、真实小 U-Net、四个 Gloo CPU 进程的全局归一化、精确保存步数、
中途续训、评测样本计数和固定噪声。FID 管线单元测试使用测试替身，**不是实测初始 FID**。
本机没有 CUDA，尚未完成 H100 训练或真实 Inception 50k FID；服务器的初始验收不能跳过。

这 12 组是单 seed 的超参数筛选。相对初始 checkpoint 的变化不等于对“等量 MeanFlow 继续训练”
的因果改进证明，也不保证得到老师的 2.7。最终论文结论还需要独立 seed 验证和合适对照，
这些额外训练没有加入当前 sweep。
