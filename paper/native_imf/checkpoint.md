# ImageNet-256 · 原生 iMF-B/2 完整训练权重核验

**可以从第 800,640 步恢复。** 已在 CPU 上实际读取全量训练状态，核对原版模型及加入 Bellman 后的模型结构。未执行训练更新、生成样本或测量 FID。本记录只覆盖 B/2。

## 来源与完整性

- 使用作者发布的 [iMF-B-2-full.zip 固定版本](https://huggingface.co/Lyy0725/iMF/blob/fbc11eb6687c5b6cff9beec1e6bb28fd2be46adb/iMF-B-2-full.zip)，文件大小为 2,139,956,227 字节。逐字节计算的 SHA-256 与 [作者仓库的 LFS 元数据](https://huggingface.co/api/models/Lyy0725/iMF?blobs=true) 一致。
- SHA-256 为 `c7c3f966385f6f9b6b2ffff767459d25cbc4188129e8a606e2d0a145ffff1e68`。
- 核对了 [官方 JAX 代码](https://github.com/Lyy-iiis/imeanflow/tree/bf60cd7cb653f6628e59d48034b333c5eba445e2)，使用 JAX 0.4.38、Flax 0.10.4、Orbax 0.11.5。大文件单独保存。

## 恢复与交叉核验

以训练模式的 `imfDiT_B_2` 和形状为 (1, 32, 32, 4) 的输入建立抽象参数树。按[官方训练状态](https://github.com/Lyy-iiis/imeanflow/blob/bf60cd7cb653f6628e59d48034b333c5eba445e2/utils/trainstate_util.py)构造带 EMA、AdamW 和可调用学习率调度的目标结构，用 `flax.training.checkpoints.restore_checkpoint` 读取解压目录。对未改动的官方模型和本次补丁模型分别通过了结构检查。另用 TensorStore 直接读取 OCDBT 内的三个计数器，数值与恢复结果一致。

| 检查项 | 实测结果 |
|---|---|
| 全局步数、Adam 计数、学习率调度计数 | 均为 800,640 |
| 训练参数与 EMA | 各 290 个数组，键、形状、类型匹配，全部有限 |
| Adam 一阶矩与二阶矩 | 各 290 个数组，与参数树匹配，全部有限 |
| 主干、平均速度头、瞬时速度头 | 4 个共享块，两个分支各 8 个块，各有独立的最终投影 |
| 双头训练模型参数量 | 145,596,960，单独的瞬时速度分支含 56,661,776 个参数 |

## 续训注意事项

把 `load_from` 指向含 `_METADATA` 的 `iMF-B-2-full` 解压目录的绝对路径。两臂使用相同的在线参数、EMA 和优化器状态，保留原生双头损失，仅改变 Bellman 系数。启动时核对三项计数，以实际新增步数记录预算。若每轮仍有 1,251 步，恢复点正好是 640 轮。[原版循环](https://github.com/Lyy-iiis/imeanflow/blob/bf60cd7cb653f6628e59d48034b333c5eba445e2/train.py#L118-L168)将总轮数当作终点，沿用 640 轮会直接结束。换批量时另核算每轮步数。模型权重可恢复不等于验证了完整的数据管线、训练进程或评测分数。
