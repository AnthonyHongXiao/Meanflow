# β-Flow · ICML 2027 内部稿 v14

用 TeX Live 运行下列命令。论文和独立样图页都可离线编译，图表已随附。正文 6 页，加参考文献及附录共 22 页。未投稿。作者和历史实验元数据在源码中，整包不适合匿名投稿。

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error gallery.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error paired-tables.tex
```

论文题为 β-Flow for MeanFlow Post-Training with Two-Step Targets。附录 C 给出单步和两步 FID 可以反向变化的例子。附录 H 用一页说明训练阶段、特征统计和 Jacobian energy 的实测结果。附录 I 展示 L/2 到 120k 的曲线、Snap XL/2 用同一 EMA 更换中点的复测，以及原生 iMF 和 IMM 的首轮结果。

## 复核

```sh
python3 analysis/display_tables.py
python3 analysis/beta_effect.py
python3 analysis/b2_curves.py
python3 analysis/l2_trajectory.py
python3 analysis/pairs.py --check
python3 analysis/check.py
python3 analysis/check_opening.py
```

需要 NumPy、Pillow 和 Matplotlib。重新绘制图 3、5 和 7 需要 TeX Live 的 Times 字体和 Computer Modern 数学字体。除 CIFAR-10 消融表外，绝对 FID 向零截断至小数点后两位。差值与排名在截断前计算。

- 第 6 页两张主表只有两列分数。Starting point FID 是本组对发布权重在零步时的实测，Post-training FID 是以该权重为起点后训练所得的 EMA 实测。表 1 的 15 行按 NFE 1 / 2 排列，表 2 的 3 行按 NFE 1 / 2 / 4 / 6 排列。表 2 第一行的起点未测 NFE 4、6，保留短横线。data/paired.csv 的 start 和 post 成对存放原始分数、显示分数、样本数、评测种子和来源。
- 第 5 页图 3 展示在相同起点、更新次数和采样网格上 β=0.1 相对 β=0 的 FID 变化。P=0 到 24k，P=75% 到 72k。NFE 1 和 2 共 32 组，负值表示正则带来改善。CIFAR-10 的短训对照原始数值保留在 data/cifar_matched.csv。
- 附录 E 的表 5 对每个纳入的后训配置只报告一行。按正式评测的完整精度 NFE 2 FID 选最低点，NFE 1 采用同一 EMA。B/2 用固定 h=0.36，普通 MF L/2 用 h=0.20，其他用各检查点原筛选网格。Snap 48K 在选定网格之外的事后复测单独放在附录 I。新增轮数按 5,004 次更新一轮取最近整数，Updates 保留准确步数。表 6 仍区分筛选与独立复测。
- 第 18 页的图 5 连接 0、6、12、24、48 和 72k 六个实测点。黑点来自 data/starts.csv，对应 [ZhuYu 发布权重的 50k 实测](https://github.com/AnthonyHongXiao/Meanflow/blob/abc67ee/reproduction/results/imagenet-b2-posttraining/release-seed-0.json)。两步评测的第一段从 h=0.40 变为 h=0.36，变化同时包含采样路径与训练的影响。四条 MF 曲线的 48 个检查点均已核对四步和六步数据，灰色共享边界曲线只有一步和两步评测。
- 表 8 直接读取 data/cifar.csv 中 22 组实验前 10 轮的 220 条记录，按完整精度选择每档最低 FID，显示第 10 轮和最低值时向零截断至小数点后六位。
- 第 22 页图 7 给出 ZhuYu SiT-L/2 共享边界续训的 42 个观测点。在 108k 时一步 FID 首次低于起点，120k 达到 3.87 / 3.23。起点和终点的两步中点不同。公式 (45) 将 Snap XL/2 的两步 FID 变化按训练和采样网格拆开。表 1 保留按既定规则选出的网格，附录单独给出事后固定网格复测。
- 第 22 页表 12 对比原生双头 iMF B/2 的两种批量和 IMM 的首轮结果。批量 256 和 1024 的 iMF 各处理 1,281,024 个样本，分别更新 5,004 和 1,251 次。原生 iMF 保留双头、EMA、AdamW 和原损失，IMM 从发布 EMA 初始化，使用新优化器。两者都缺同预算 β=0 对照。native_imf 目录包含独立补丁、检查脚本及恢复记录。
- 图 1 为 8 列样图中的前 4 列，Figure 1 的 iMF 行使用作者推理权重。附录 G 的 120 个图位属于另外三套对照。此前的 hinge 在附录 F.2。

v14 补入 ZhuYu L/2 在普通 MF 主损失下的 XT 记录。P=50%，学习率 3e-6，β=0.1。data/l2_mf.csv 逐行取自[原始固定路径记录](https://github.com/AnthonyHongXiao/Meanflow/blob/cee5d3817ec9f13aac13a97fea7d58dc78be1f11/reproduction/results/imagenet-curves/fid.csv#L302-L461)中的 l_source 和 l_xt_official_r50_w0p1，按 seed 0、50,176 张图、NFE 1 和 2 筛出 14 行。6 个后训测点的两档最低均在 3,000 步，最后一次评测在 18,000 步，训练在 19,535 步停止。共享边界版本另列 120,000 步。两者的中点和时长不同。核查 v13 盘点清单时请按固定版本的行号，并按实验标识匹配新版。

记录来自 [MeanFlow 固定版本](https://github.com/AnthonyHongXiao/Meanflow/tree/6fdb7ac7fe98161751576d220a8d606a82e465ad/reproduction)。本版增加了[后训练记录](https://github.com/AnthonyHongXiao/Meanflow/tree/4c03a5b238445e4f7d2a43a1c29aff3611c5f9ab/reproduction/results/posttrain-t12-01)。data/b2_nfe2_screen.csv 记录筛选与独立复测，data/cifar_matched.csv 记录配对路径和 EMA 摘要，data/imagenet_late.csv 补充 L/2 及 Snap XL/2。data/l2_120k.csv 和 data/snap_48k.csv 保存两条曲线的逐点数值，data/posttrain 保存了两组 Snap 48k 的正式评测与复测、原生 iMF 和 IMM 的评测记录。编稿时没有重跑训练或重新计算 FID。

附录表 6 的两组 CIFAR-10 无条件生成基线均按 NFE 1 / 2 / 4 / 6 排列。[Zhou 等人 Table 1](https://arxiv.org/pdf/2503.07565#page=7) 报告的 IMM 为 3.20 / 1.98 / - / -，[Kim 等人 Table 1](https://arxiv.org/pdf/2310.02279#page=8) 报告的 CTM 为 1.98 / 1.87 / - / -。两者目前只有引用值，未列入主表。

## 主表的结果来源与执行计划

B/2 第 200,160 步使用已完成的 P=0、β=0.1 轨迹，等预算 β=0 续训暂停，终点仍待回传。XL/2 没有同预算纯 MF 续训。原生 iMF B/2 已有首轮，原生 iMF XL/2 只有起点，放在附录 I。表 1 将以 ZhuYu MF 为起点、共享边界的 iMF_sb 与原生双头 iMF 分列。ImageNet IMM 的起点为本组实测 s_a1，w=1.25。使用 CFG 的一步对应两次网络计算。已测数值与新排程分开记录。[训练端任务单](https://github.com/AnthonyHongXiao/Meanflow/blob/9a52eb57df7b3e7355c895fce2b7565c2dbb38e8/reproduction/POSTTRAIN-T12-01.md) 规定各项任务和验收口径。native_imf 中的双臂示例仅供额外对照时参考。

## 样图与权重

[存储核查](https://github.com/AnthonyHongXiao/Meanflow/blob/4c03a5b238445e4f7d2a43a1c29aff3611c5f9ab/reproduction/results/reconnect-20261229/storage.md)记录了保留的 CIFAR-10 长训第 9 轮和 ZhuYu B/2 第 200,160 步 EMA。CIFAR-10 短训第 6,248 步的分数仍有原始记录，XT 权重已清理。附录 G 的 C 组样图需要恢复对应权重或重新配对训练。第 9 轮长训权重不能代替这组短训。

每个方法的样图、噪声哈希和文件哈希在 figures/opening。尚缺 snap-xl-mf-bellman-20261223 的 snap_xt_p0 第 6000 步 EMA，不能拿其他模型替换。拿到正确权重后，先核对来源与摘要，导出纯权重 state_dict，按 export_opening.py 的 --ema 和 --ema-sha256 参数使用。输出只接受匹配的模型键名。填图后须更新图注和附录中缺图说明。

本次采样使用 Python 3.11 和 PyTorch 2.4.0 CPU。复现实验须另备公开代码和权重，默认以项目 tmp 为根目录，也可用 --tmp 指定。安装对应仓库依赖后，每个方法单独运行 python3 analysis/export_opening.py MODEL。模型与 VAE 的摘要见脚本和 JSON。

- mf 和 alpha 依赖 [Snap](https://github.com/snap-research/alphaflow/tree/b0fef77d8bf16ac4257080c55542b3f6205a8d82) 放在 repro-snap，[两份 XL/2 CFG 权重及 sd_vae_ft_ema.pt](https://huggingface.co/snap-research/alphaflow/tree/main) 放在 repro-snap-assets。遵循 scripts/evaluate.sh。α-Flow 两步使用 0.55 和额外噪声。
- imf 依赖 [iMF PyTorch](https://github.com/Lyy-iiis/imeanflow/tree/04687983e821b3ad01f54f03dc44194a33c20c54) 放在 repro-imf，[XL/2](https://huggingface.co/Lyy0725/iMF/blob/main/iMF-XL-2.pth) 存为 repro-imf-assets/imf.pth，[MSE VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse) 的配置与 safetensors 放在 repro-imf-assets/vae。
- beta 依赖上述 Snap 的 MF 底座、原生解码器和已核实的后训练 EMA。当前包不含模型、训练集或凭据。

ICML 模板来自 [官方格式包](https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip)。署名、声明、引文及会议最新政策仍须作者最终确认。
