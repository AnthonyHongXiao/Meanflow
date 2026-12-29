# β-Flow · ICML 2027 内部稿 v12

用 TeX Live 运行下列命令。论文和独立样图页都可离线编译，图表已随附。正文 6 页，加参考文献及附录共 21 页。未投稿。作者和历史实验元数据在源码中，整包不适合匿名投稿。

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error gallery.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error paired-tables.tex
```

论文题为 β-Flow for MeanFlow Post-Training with Two-Step Targets。附录 C 给出单步和两步 FID 可以反向变化的例子。附录 H 用一页说明训练阶段、特征统计和 Jacobian energy 的实测结果。现有证据不能确定唯一原因。

## 复核

```sh
python3 analysis/display_tables.py
python3 analysis/b2_curves.py
python3 analysis/pairs.py --check
python3 analysis/check.py
python3 analysis/check_opening.py
```

需要 NumPy、Pillow 和 Matplotlib。重新绘制图 5 时，Matplotlib 使用 TeX Live 的 Times 字体和 Computer Modern 数学字体。两张主表的 Method 列使用原方法名 MeanFlow、iMF、IMM 和 CTM。表 1 按 NFE 1 / 2 排列，表 2 按 NFE 1 / 2 / 4 / 6 排列。表 2 对未测或未报告的档位用短横线占位。配对实验左列为相同初始化下仅用原损失续训，右列为加入 XT 一致性项的续训。除 CIFAR-10 消融表外，绝对 FID 向零截断至小数点后两位，差值与排名在截断前计算。data/paired.csv 同时提供配对实验各 NFE 的原始分数和显示分数。M 为等预算原损失续训实测，W 为公开权重复测，R 为论文报告，+ Bellman 数值均为本组后训练实测。Pending 表示待测，N/A 表示本次没有相应规格的权重。

- 第 6 页的表 1 和表 2 分别列 ImageNet-256 和 CIFAR-10。附录 E 的表 5 和表 6 保留文献、不同训练预算及筛选最低值对照。脚本核验其中 68 个本地数值。
- 第 18 页的图 5 连接 0、6、12、24、48 和 72k 六个实测点。黑点来自 data/starts.csv，对应 [ZhuYu 发布权重的 50k 实测](https://github.com/AnthonyHongXiao/Meanflow/blob/abc67ee/reproduction/results/imagenet-b2-posttraining/release-seed-0.json)。两步评测的第一段从 h=0.40 变为 h=0.36，变化同时包含采样路径与训练的影响。四条 MF 曲线的 48 个检查点均已核对四步和六步数据，灰色共享边界曲线只有一步和两步评测。
- 表 8 直接读取 data/cifar.csv 中 22 组实验前 10 轮的 220 条记录，按完整精度选择每档最低 FID，显示第 10 轮和最低值时向零截断至小数点后六位。
- 原生 iMF 对照从作者提供的 ImageNet full 权重开始。论文报告值作为已收敛参考，这是工作假设。主计划只续训 +β 分支，保留双头、EMA、Adam 和原损失。native_imf 目录包含独立补丁、检查脚本及恢复记录。截至本次实验记录，原生 B/2 已开始续训，暂无终点评测。共享边界实验单独标记。
- 图 1 为 8 列样图中的前 4 列，Figure 1 的 iMF 行使用作者推理权重。附录 G 的 120 个图位属于另外三套对照。此前的 hinge 在附录 F.2。

记录来自 [MeanFlow 固定版本](https://github.com/AnthonyHongXiao/Meanflow/tree/6fdb7ac7fe98161751576d220a8d606a82e465ad/reproduction)。本版增加了[后训练记录](https://github.com/AnthonyHongXiao/Meanflow/tree/8b2822f51a39ee76a331f066ba9e91ec276ec543/reproduction/results/posttrain-t12-01)。data/b2_nfe2_screen.csv 记录筛选与独立复测，data/cifar_matched.csv 记录配对路径和 EMA 摘要，data/imagenet_late.csv 补充 L/2 及 Snap XL/2。编稿时未重新计算 FID。

表 2 的两组 CIFAR-10 无条件生成基线均按 NFE 1 / 2 / 4 / 6 排列。[Zhou 等人 Table 1](https://arxiv.org/pdf/2503.07565#page=7) 报告的 IMM 为 3.20 / 1.98 / - / -，[Kim 等人 Table 1](https://arxiv.org/pdf/2310.02279#page=8) 报告的 CTM 为 1.98 / 1.87 / - / -。data/paired.csv 将两组基线标记为 published。两者的 + Bellman 对照均尚未测量。

## 主表的结果来源与执行计划

B/2 第 200,160 步使用已完成的 P=0、β=0.1 轨迹，等预算 β=0 续训暂停，终点仍待回传。XL/2 的 W 行使用已测发布模型，训练轮数和采样路径见附录。iMF 取原文 Table 3，ImageNet IMM 取原文 Table 2 的 w=1.25。使用 CFG 的一步对应两次网络计算。已测数值与新排程分开记录。[训练端任务单](https://github.com/AnthonyHongXiao/Meanflow/blob/9a52eb57df7b3e7355c895fce2b7565c2dbb38e8/reproduction/POSTTRAIN-T12-01.md) 规定各项任务和验收口径。native_imf 中的双臂示例仅供额外对照时参考。

## 样图与权重

每个方法的样图、噪声哈希和文件哈希在 figures/opening。尚缺 snap-xl-mf-bellman-20261223 的 snap_xt_p0 第 6000 步 EMA，不能拿其他模型替换。拿到正确权重后，先核对来源与摘要，导出纯权重 state_dict，按 export_opening.py 的 --ema 和 --ema-sha256 参数使用。输出只接受匹配的模型键名。填图后须更新图注和附录中缺图说明。

本次采样使用 Python 3.11 和 PyTorch 2.4.0 CPU。复现实验须另备公开代码和权重，默认以项目 tmp 为根目录，也可用 --tmp 指定。安装对应仓库依赖后，每个方法单独运行 python3 analysis/export_opening.py MODEL。模型与 VAE 的摘要见脚本和 JSON。

- mf 和 alpha 依赖 [Snap](https://github.com/snap-research/alphaflow/tree/b0fef77d8bf16ac4257080c55542b3f6205a8d82) 放在 repro-snap，[两份 XL/2 CFG 权重及 sd_vae_ft_ema.pt](https://huggingface.co/snap-research/alphaflow/tree/main) 放在 repro-snap-assets。遵循 scripts/evaluate.sh。α-Flow 两步使用 0.55 和额外噪声。
- imf 依赖 [iMF PyTorch](https://github.com/Lyy-iiis/imeanflow/tree/04687983e821b3ad01f54f03dc44194a33c20c54) 放在 repro-imf，[XL/2](https://huggingface.co/Lyy0725/iMF/blob/main/iMF-XL-2.pth) 存为 repro-imf-assets/imf.pth，[MSE VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse) 的配置与 safetensors 放在 repro-imf-assets/vae。
- beta 依赖上述 Snap 的 MF 底座、原生解码器和已核实的后训练 EMA。当前包不含模型、训练集或凭据。

ICML 模板来自 [官方格式包](https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip)。署名、声明、引文及会议最新政策仍须作者最终确认。
