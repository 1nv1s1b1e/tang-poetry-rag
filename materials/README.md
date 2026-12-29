# 诗词原文与出处问答系统 · 结课材料

[完整材料 ZIP，22.3 MB](https://github.com/1nv1s1b1e/tang-poetry-rag/raw/refs/heads/materials/v1.0.0/materials/submission.zip) · [课堂展示 ZIP，7.7 MB](https://github.com/1nv1s1b1e/tang-poetry-rag/raw/refs/heads/materials/v1.0.0/materials/classroom.zip)

完整材料含报告、源代码、A 组 LoRA 增量参数、实测视频、演示稿和复测结果。课堂展示包保留 PPTX、投影 PDF、一分钟录屏和两份可离线使用的交互网页。任选一份下载并完整解压，用浏览器打开“从这里开始.html”。如果浏览器显示 GitHub 文件页，点击下载原始文件即可。

| 入口 | 可以做什么 |
| --- | --- |
| [正式报告](https://github.com/1nv1s1b1e/tang-poetry-rag/blob/v1.0.0/reports/SZ2616086-%E8%A2%81%E6%98%8E%E5%AE%87-01-NLP.md) | 查看数据来源、系统实现、对照实验、局限和小组分工 |
| [网页实测录屏](https://github.com/1nv1s1b1e/tang-poetry-rag/blob/v1.0.0/reports/demo.mp4) | 观看画面找诗、错配纠正、连续接句和长文比较 |
| [源码固定版本](https://github.com/1nv1s1b1e/tang-poetry-rag/tree/v1.0.0) | 安装环境、建库、运行 FastAPI |
| [复现说明](https://github.com/1nv1s1b1e/tang-poetry-rag/blob/v1.0.0/REPRODUCE.md) | 检查训练、索引、评估和实测输出 |

离线读本可以在 12,000 首诗中查题名、作者或原句，点选上下句。模型回答显示的是保存的演示记录。实验对照页可切换检索版本、位置条件和候选顺序。现场使用新问题生成解读需要独立部署问答服务。压缩包中不含预先下载的基座大模型。

## 发布后的重训复核

同一份 A 组 LoRA 权重重新加载后，两批题的逐题预测和归档一致。固定同一训练种子从头再跑，合成题仍答对 192/192，36 道自然问法有一道从选对变成了没有匹配，结果为 33/36。这个补充实验单独保存，原来的压缩包和正式版本保持不变。[查看不同的那道题、运行命令和实测记录](reproduction/README.md)

## 文件校验

| 文件 | SHA256 |
| --- | --- |
| [submission.zip](submission.zip) | `52a45a43b344cf3be26319965913515d58b8852622b57363b228c83bee3829f0` |
| [classroom.zip](classroom.zip) | `0ceef12f8cf82adf5010d9ce129b0165ba2a62e8263d0d443e8c4a68b9603c06` |

两个压缩包都包含各自的文件校验清单。项目代码对应 [v1.0.0](https://github.com/1nv1s1b1e/tang-poetry-rag/commit/ac5398dd1a50f85c299a69fd4aa5270711dd89bc)，材料分支只在此版本之上新增本目录。
