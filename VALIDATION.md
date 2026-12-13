# 本地复核

复核日期为本次整理日期 2026-12-13。使用现有 Python 3.13.9、ONNX Runtime 1.20.1、tokenizers 0.22.2 及本地固定版本模型和语料；未修改全局环境。requirements.txt 声明的 ONNX Runtime 为历史项目使用的 1.23.2，本机复核环境有此差别。

## v0.1.0

- 本地由12000首原文重建 BM25 与512维向量索引，未提交缓存。
- `python -m unittest discover -s tests -v`：9/9 通过，37.899 秒，包含真实向量、混合和词法路径、原文一致性、消歧、多轮和无效引用回退。
- `python scripts/verify_archives.py`：首次归档36条逐例的 Top1、Recall@5 和引用 F1 重算全部匹配。
- `python -m scripts.verify_retrieval`：vector 8/12、Recall@5 11/12；BM25 9/12、10/12；hybrid 9/12、10/12，与首次归档检索指标一致；36条 Top5 ID 列表也逐条完全一致。
- `python -m tangrag ask --question "柳宗元江雪原文" --no-generation`：返回 verified-extraction、原文与固定来源引用。

上述检索回放没有调用生成后端。历史引用 F1 0.75 来自保留的首轮真实回答，未将本次无生成结果包装成同一次实测。源码还原范围见 PROVENANCE.md。
