# MUTTON2-DELIVERY-20270102 · 请交付 XL/2 的两份 EMA

**状态为请求交付。第一阶段的只读盘点已经完成。请在下次同步时优先处理本单，回执后直接交付下列四个已有文件。** 客户端已在 Mutton2 准备好接收目录。此单只授权从 181 读取并传输已有文件，112 无需操作。两台源服务器均不运行实验，不使用 GPU，不改队列。

[逐文件交付清单](MUTTON2-DELIVERY-20270102.json) · [已完成的盘点](results/mutton2-assets-20270102/status.json) · [源文件索引](results/mutton2-assets-20270102/inventory.csv)

## 交付范围

请按 181 的 JE-SPLIT-02 现有导出目录，匹配 ZhuYu SiT-XL/2、`xl_imf_xt_w1_p50`、共享边界 iMF、XT、β = 0.1、seed 137。先传 R041，后传 R040。共 5,414,267,569 字节，约 5.41 GB。

| ID | 原文件名 | 字节 | 已记录的 EMA 文件 SHA-256 |
|---|---|---:|---|
| R041 | `xl-6000-ema.pt` | 2,707,133,351 | `6e4fe9c96d5ff4097a2d15f0aa17b1c9f1f04aa607bd26d0a7461a3a15177fef` |
| R041 | `xl-6000-ema.json` | 282 | 仅随权重交付 |
| R040 | `xl-24000-ema.pt` | 2,707,133,653 | `04a6cfa7704ba3762f803b3b75cb2a6b3a1f6729b4ddbdccdee3db02747d365a` |
| R040 | `xl-24000-ema.json` | 283 | 仅随权重交付 |

同名 JSON 的摘要字段对应其配套的 PT 文件。请保留文件原名和原始字节。排除缺少 `-ema` 后缀的另一种封装、9K 完整断点、其他权重、训练数据、环境与日志。找不到时标记缺失。不要加载模型、重新导出、重新计算 FID、重放或删除源文件。

## 交付方式

1. 通过已有、已获授权的私有文件传输通道交给请求方。目标为请求方在 **Mutton2** 的 MeanFlow 项目根目录下 `runs/nfe-split-20270102/incoming/`。使用接收方自己的账户和已确认的目录，不要按 181 的用户名推断目标。可经连接源端的电脑转交。仅在目标身份和路径已确认时传送。
2. 若已有到该目录的授权通道，按文件顺序传，支持续传。传输过程中使用临时后缀，完成后再以原文件名交付。已有同名文件先核对，匹配则跳过，有冲突则暂停并报出对应 ID。保护原件，不覆盖，不启用删除同步。接收端会在使用前独立校验 SHA-256。
3. 若没有可用私有通道，立即回报 `blocked_private_route`，说明需要请求方提供哪种转交方式。不要索要或写入密码、密钥、令牌。不要新建公共链接、开放服务或修改服务器访问权限。**本仓库公开，GitHub 只收脱敏回执，严禁把文件放进提交、LFS、附件或 Release。**

## 回执

请在交接电脑的 Git 工作区新增 `reproduction/results/mutton2-assets-20270102/delivery.json` 并推送。保留第一阶段的 status.json 和 inventory.csv。首次回报 `received`，后续按实际情况更新。不要把已找到、已准备或仅传到中转机记录为目标端已收到。

- 记录 task、received_commit、received_utc、updated_utc、status。
- files 逐项给出 id、filename、bytes_sent、status、destination_verified。未核验用 null。阻塞时用 blocker 记录脱敏原因。仅当接收端核对了这两份 EMA 的完整哈希并收到两个 JSON 后才能记为 `verified_at_destination`。
- 禁止提交内部绝对路径、登录标识、私有链接、传输凭据或日志。接收方负责在 Mutton2 上做实验，源端交付后即可结束。
