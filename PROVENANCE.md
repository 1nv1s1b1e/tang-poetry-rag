# 归档与还原说明

本仓库在实际整理当日创建提交和标签，不回填历史提交日期。历史实验时间仅保留在测量文件和报告正文中。

首次完整源码未存档。初始包中的 core.py 更早：其中 vector 参数仍走融合，编码器为 PyTorch，尚无 factual；但首轮实测 JSON 已有 verified-extraction。中间打包的 core.py 已有标题意图、半句匹配和 factual，无法据此唯一确定首次实测的完整源码。

v0.1.0 使用最早 core.py 的检索与早期回答逻辑，明确借入现存 ONNX 编码器、纯向量对照分支、CLI/Web/评测脚手架形成可运行还原。首轮 JSON 已有事实抽取，故另借入中间包 factual 和调用入口，支持原文、作者、首末句与上下句核验；其精确实现是否与首轮一致无法确认。不能将该标签的所有代码视为首次实测代码，也不能把之后的代码差异全部称为两轮实测之间的新功能。历史指标与本次回放分别报告。

来源校验 SHA256（来源包不入库）：

| 来源 | SHA256 |
|---|---|
| tangrag-initial.tar.gz | 44dbcf37539bbbed974d8a72c24e806ef609c753ef2b53092845a11ac34c3ad2 |
| tangrag-code.tar.gz | 8cde50a330f91675424e15dd5110ec4e591c53e8e67d2aa37a8848b0dc25de66 |
| 原始 results-iteration1.json | 8c21f43c3895364fb55d96dac34f996724bb59894e4c7940a873291edbc856c8 |

首次 JSON 对象完全保留，文件重命名为 evaluation/iteration1-results.json，规范文本末尾换行。真实首次 HTML 仅替换机器部署说明、规范行尾空格并添加还原限制注记；不新增测量或改写原始指标。README 与报告生成模板重新整理，避免生成机器路径或把归档指标用于当前运行报告。

数据原文、模型及索引位于 Git 忽略目录。代码许可尚由作者决定，上游语料许可保留在 data/SOURCE-LICENSE。
