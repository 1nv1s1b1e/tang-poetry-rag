# 本地复核

复核日期为本次整理日期 2026-12-13。使用现有 Python 3.13.9、ONNX Runtime 1.20.1、tokenizers 0.22.2 及本地固定版本模型和语料；未修改全局环境。requirements.txt 声明的 ONNX Runtime 为历史项目使用的 1.23.2，本机复核环境有此差别。

## v0.1.0

- 本地由12000首原文重建 BM25 与512维向量索引，未提交缓存。
- `python -m unittest discover -s tests -v`：9/9 通过，37.899 秒，包含真实向量、混合和词法路径、原文一致性、消歧、多轮和无效引用回退。
- `python scripts/verify_archives.py`：首次归档36条逐例的 Top1、Recall@5 和引用 F1 重算全部匹配。
- `python -m scripts.verify_retrieval`：vector 8/12、Recall@5 11/12；BM25 9/12、10/12；hybrid 9/12、10/12，与首次归档检索指标一致；36条 Top5 ID 列表也逐条完全一致。
- `python -m tangrag ask --question "柳宗元江雪原文" --no-generation`：返回 verified-extraction、原文与固定来源引用。

上述检索回放没有调用生成后端。历史引用 F1 0.75 来自保留的首轮真实回答，未将本次无生成结果包装成同一次实测。源码还原范围见 PROVENANCE.md。

## v0.2.0

- 最终来源的16项单元测试全部通过，16.077秒。覆盖实际词法/向量/融合检索、上下句核验、引用语法回退、同名消歧、多轮、索引语料不匹配和拒答。
- 两轮归档共72条记录的 Top1、Recall@5、引用 F1 均重算匹配；两轮 JSON 与原始来源解码后的对象完全相同。
- 二版真实检索回放：vector 8/12、Recall@5 11/12；BM25 9/12、10/12；hybrid 10/12、11/12。36条 Top5 ID 列表逐条与最终历史归档完全一致。
- 二版无生成 CLI 对“明月松间照出自哪首诗？”返回核验抽取来源《山居秋暝》及实际引用。
- 两版 `evaluate --no-generation` 均完成36条评测与7/7行为检查；该模式 hybrid 引用F1分别为0.667与0.833，来自本次无生成输出，不替换历史有生成结果的0.750与0.917。
- 二版 Web 冒烟：首页、健康状态、当前报告均返回HTTP 200；天气问题经API返回 refused。
- 报告渲染复核：当前运行 Markdown 写入忽略的 reports/current.md；调用 render_report 后归档中文报告字节保持不变，历史 HTML/MD 的 hybrid 引用F1均为0.917，保留35,704与35,532 tokens测量，曲线链接指向现存归档文件。

未重跑历史生成模型与长上下文服务；历史引用F1、后端token用量与耗时仅作为真实归档保留。本地检索排名的一致性不证明生成文本可以逐字复现，也不消除 v0.1 源码还原的不确定性。
