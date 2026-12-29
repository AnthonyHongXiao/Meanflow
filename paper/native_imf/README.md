# 公开 iMF 权重 + Bellman（XT）对照

本目录提供验证用补丁，尚无续训结果。首选在 ImageNet-256 上从 [作者的 iMF-B/2 完整训练状态](https://huggingface.co/Lyy0725/iMF/blob/main/iMF-B-2-full.zip) 做短对照。扩展到 M、L 或 XL 时使用各自的 [full 包](https://huggingface.co/Lyy0725/iMF/tree/main)。本地从 MeanFlow 出发的共享边界实验独立存档。用于画样图的 Torch 推理权重缺少恢复这套 JAX 训练的完整状态。

## 原生主损失和附加项

保留 [作者的 JAX 双头实现](https://github.com/Lyy-iiis/imeanflow/blob/bf60cd7cb653f6628e59d48034b333c5eba445e2/imf.py)，包括速度头、JVP、引导、标签丢弃和自适应权重。令

$$
F_{a,b}(z)=z-(a-b)u_\theta(z,a,a-b,c),\qquad
c=(y_{\rm drop},\omega,t_{\min},t_{\max}).
$$

训练时 $s\sim U(r,t)$。两段用当前网络的平均速度头，复用直接分支的标签和所有引导条件。第二次调用在预测的 $z_s$ 上进行，时间参数为 $s$、跨度为 $s-r$。原生引导用的瞬时速度头和直接主损失保持原样。

$$
L=L_{\rm iMF}+\beta\,\mathbb E\bigg[
\frac{\mathbf1_{t-r>0.02}}{d}\left\|
F_{t,r}(z_t)-\operatorname{sg}\left[F_{s,r}(F_{t,s}(z_t))\right]
\right\|^2\bigg].
$$

附加项按整批平均，含被屏蔽样本的零项。首个续训更新就启用，训练多两次前向，推理不变。这里选用 XT，等价于按 $(t-r)^2$ 加权的平均速度一致性损失。配置字段是 `model.bellman_beta`，原生的 `model.cfg_beta` 保持不动。

## 在干净的作者仓库中应用

将环境变量 `PATCH_DIR` 指向本目录的绝对路径。使用适配实际加速器的作者依赖环境。补丁保留作者的分布式启动逻辑和输入管线。三个工具模块使用 jax.tree_util 的同名树操作，避免调用旧版 JAX 顶层别名。这部分已检查补丁应用和语法，完整分布式训练仍需验证。

```sh
git clone https://github.com/Lyy-iiis/imeanflow.git imf-pair
cd imf-pair
git checkout --detach bf60cd7cb653f6628e59d48034b333c5eba445e2
git apply --check "$PATCH_DIR/native-imf-xt.patch"
git apply "$PATCH_DIR/native-imf-xt.patch"
JAX_PLATFORMS=cpu python3 "$PATCH_DIR/check_native.py"
```

## 两组续训

先按作者文档处理原生 MSE VAE latents 和配套 JAX FID 统计。核验 full 包解压后的目录层级，记录文件摘要以及恢复的 step、两个头、EMA 和优化器状态。若 full 包与作者恢复接口不兼容，先排查并记录，避免悄悄随机初始化。建议先在小批量上核实两臂恢复状态相同、梯度有限、附加项非零，再进行完整评估。以下为 B/2 一轮试验建议，需在作者 JAX 集群环境运行。

```sh
for beta in 0.0 0.1; do
  python3 main.py --workdir="${OUT:?}/imf-b2-beta-$beta" \
    --config=configs/load_config.py:train \
    --config.load_from="${FULL_CKPT:?}" \
    --config.dataset.root="${LATENTS:?}" \
    --config.fid.cache_ref="${FID_STATS:?}" \
    --config.training.added_epochs=1 \
    --config.training.learning_rate=0.000003 \
    --config.training.warmup_epochs=0 \
    --config.sampling.omega=8.0 \
    --config.model.bellman_beta="$beta" || exit 1
done
```

`added_epochs` 从恢复的步数再走指定轮数，防止恢复步数已到原配置上限时循环为空。完整恢复后不重置 Adam 或 EMA。两个分支须分别从同一原始状态启动，固定批量、设备布局、数据顺序、随机种子和学习率。另列未续训起点，两个续训分支逐预算固定样本、标签、引导、时间网格和评估器，NFE 1 与 2 均用 50k。此处将 B/2 的单步引导强度由训练模板的 7.5 改为作者评估配置的 8.0，区间保持 [0.40, 0.65]。作者训练流程默认只评估一档 NFE，第二档需用同一套原生 EMA 评估流程单独运行。切勿以论文 FID 替代同预算原损失续训成绩。

## 已验证的范围

- 针对上述 commit 的全新副本，通过 `git apply --check`、应用和 Python 语法检查。
- 本地 CPU 使用 Python 3.11、JAX 0.4.38、Flax 0.10.4。用作者的双头 imfDiT 缩小为两层，给初值为零的输出层加固定随机扰动，模拟非零权重。无优化器更新。关闭辅助项时，原始与补丁版的损失、指标和全部梯度逐元素相等。开启辅助项时，主损失保持相同，u 输出层梯度改变，v 独有层梯度保持相同。
- 额外检查教师支路梯度为零、小时段掩码、时间参数顺序以及整批均值。B/2 完整权重的双头、EMA 与 Adam 状态已实际恢复，见 [核验记录](checkpoint.md)。未使用 ImageNet 数据训练、测 FID 或验证分布式运行。
