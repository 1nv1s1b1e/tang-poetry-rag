# 唐诗原文 RAG

本地独立课程项目。普通问答支持原文检索、同名消歧、多轮作品选择、来源引用和生成失败时抽取回退。仅收录代码、小型测量与文档，语料与模型按需下载。

## 安装与运行

Python 3.11 或更新版本，在仓库目录执行：

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate；Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python download.py
python -m tangrag ingest --limit 12000
python -m tangrag index
python -m tangrag ask --question "柳宗元江雪原文" --no-generation
python -m tangrag serve --port 7860
```

浏览器打开 http://127.0.0.1:7860 。脚本应在仓库目录执行。模型与语料缓存在忽略目录 models/ 和 data/；已有相同固定版本缓存时可离线复用。索引和文档必须来自同一语料与编码器。数据来源固定 chinese-poetry/chinese-poetry commit b8594f81a89752241442f2ce267d6f66f96704ee；BGE tokenizer 固定 7999e1d3359715c523056ef9478215996d62a620；Xenova int8 ONNX 固定 75c43b069aac4d136ba6bc1122f995fedcfd2781。

生成需要自行提供兼容 OpenAI Chat Completions 的后端。设置 TANGRAG_API_BASE（含 /v1）与 TANGRAG_MODEL；默认本机 http://127.0.0.1:8000/v1、qwen3:4b-instruct-2507-q4_K_M。现有接口不注入 API key，可接入无需认证的自有本地服务。TANGRAG_ROOT 可重定向数据及输出根目录；使用 Web 时该根目录也需要 static/index.html。

## 复核与重跑

```sh
python scripts/verify_archives.py
python -m unittest discover -s tests -v
python -m scripts.verify_retrieval
python -m tangrag evaluate --no-generation
# 后端就绪后，去掉 --no-generation 重跑生成评测
```

当前生成的 evaluation/results.json、reports/report.html 均忽略，不覆盖归档。不调用生成器的检索回放只能验证 Top1 和 Recall@5，不能复现依赖生成输出的历史引用 F1。

## 第一次迭代与来源限制

v0.1.0 是现在整理的早期还原版本，提交时间为实际整理时间。原始初始包只有 core.py 与初始化文件，缺少首次实测时完整源码；中间代码包已含后来的标题意图、半句匹配和事实抽取优化，因此没有把它当作初版。

core.py 保留初始包的任意标题子串加分、完整段落匹配和早期回答策略；为可运行和公平向量对照，最小整合后来归档的 ONNX Encoder、对应索引元数据和真正的纯 vector 分支（初始包中的 vector 参数原本仍走融合）。CLI、Web、下载、12题评测脚手架由现存后期文件整合，报告渲染收敛为当前运行结果，测试按早期可用功能编写。这是明确披露的还原，不保证与历史首次测量源码逐字对应。首次归档 rows 已包含 verified-extraction，说明事实抽取在首次实测时已经存在；最早 core 比首次实测更早。本标签的早期回答策略不能被当作首轮真实策略，也不能声称事实抽取是第二轮才新增。

evaluation/iteration1-results.json 是历史真实实测归档，不由本次运行伪造：混合 Top1 9/12、Recall@5 10/12、引用 F1 0.75；纯向量 Top1 8/12。12题为公开开发题，指定题目参与语料保留；不是独立盲测。归属准确率与引用 F1 为自动代理；无效引用率不代表语义幻觉率。未做微调，不声称 LoRA 效果。所有原始测量时间、逐题回答与指标保留；机器路径如需移除，会在来源说明中明确列出。

为尽量对应首轮已存在的 verified-extraction，另借入中间包的 factual 与调用入口；这项整合不会改变检索排名，但无法保证与首轮事实处理实现完全相同。详见 PROVENANCE.md。

## 第二次迭代 v0.2.0

当前核心采用现存最终源码，保留明确标题意图、半句匹配、事实抽取、引用与逐字引文校验、不确定候选、多轮与索引一致性检查。对外配置改为通用本机后端地址；去除机器部署路径。相对于还原标签的差异不等于历史两次实测的所有差异，详见 PROVENANCE.md。

第二轮真实 JSON 在 evaluation/iteration2-results.json：hybrid Top1 10/12、Recall@5 11/12、引用 F1 11/12；vector Top1 8/12。两次原始 HTML 分别为 reports/iteration1-report.html 与 reports/iteration2-report.html，最终中文报告为 reports/课程实验报告.md，曲线为 reports/recall-iteration2.svg。evaluation/archived-long-context.json 与 archived-long-answer.json 保留真实长上下文结果；移除 tokenizer 的机器绝对路径，不改变 token 用量、回答、耗时及验证结果。

长上下文需额外指定 TANGRAG_TOKENIZER 为生成模型 tokenizer.json 所在目录：

```sh
python -m tangrag long-context
python -m tangrag ask-long --question "柳宗元江雪表达了什么意象？"
python -m tangrag prepare-sft
```

tokenizer 估算与后端 usage 分开记录。长定位仅验证复制定位能力，不能视为复杂长文推理准确率。prepare-sft 仅准备可追溯抽取示范，不运行训练。

本次复核见 VALIDATION.md。归档指标由原始逐例记录重算；本次没有接入生成模型或重跑长上下文，不据此宣称新的生成成绩。

## 许可

语料上游 MIT 许可保存在 data/SOURCE-LICENSE，仅适用于上游资料。编码器遵循上游模型许可；下载脚本指向固定公开来源。项目代码暂无额外授权声明；公开前由作者决定其代码许可证。
