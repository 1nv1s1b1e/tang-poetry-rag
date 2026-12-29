# 基于 RAG 的诗词原文与出处问答系统

本项目面向唐诗阅读。给出一句原文，可以核对出处、选择同名作品，再接着问上下句。只记得几个画面，可以从 12,000 首诗的 56,236 个段落里检索证据。系统也能核对一句诗是否属于某位作者，或从超过 32K tokens 的上下文中比较指定作品。

[最终实验报告](reports/SZ2616086-袁明宇-01-NLP.md) · [网页录屏](reports/demo.mp4) · [复现指南](REPRODUCE.md) · [实验结果复核](VALIDATION.md) · [LoRA 实验与权重](experiments/selector/README.md) · [迭代记录](HISTORY.md)

![正式版网页](reports/final-home.png)

## 快速运行

从独立仓库取固定版本，或直接进入课程提交中的 `code` 目录。后面的命令都在含 `download.py` 的项目目录执行。使用 Python 3.11 至 3.13。下列命令在 Linux、macOS 和 Windows PowerShell 中均可分行执行，激活虚拟环境的方式依操作系统而异。

```sh
git clone --branch v1.0.0 --depth 1 https://github.com/1nv1s1b1e/tang-poetry-rag.git
cd tang-poetry-rag
python -m venv .venv
```

Linux 或 macOS 执行 `source .venv/bin/activate`。Windows PowerShell 执行 `.\.venv\Scripts\Activate.ps1`。如果没有激活环境，也可将下文的 `python` 替换成虚拟环境中解释器的完整路径。

```sh
python -m pip install -r requirements.txt
python -m scripts.project setup
python -m scripts.project serve
```

打开 [本地问答页](http://127.0.0.1:7860/)。第一次运行 setup 会下载固定的诗集、编码器、重排模型及长文分词器，共 68 个文件，每个文件核对 SHA256。然后依次清洗原文、构建稀疏和整诗向量索引、构建分联索引。已有校验通过的缓存时可改用 `python -m scripts.project setup --offline`。安装依赖和首次下载需要网络。重建索引前请关闭使用同一数据目录的服务。

**没有生成服务也能使用的功能**包括原句查找、题名消歧、逐字核验、同诗多词查找、连续接句和候选浏览。查画面需要模型决定是否直接作答，比较诗意需要模型生成解读。服务不可用时系统保留候选或原文。页面上的模型状态只检查后端能否列出模型，完整可用性请用下文的接口检查。

网页右上角的[查看检索实验](http://127.0.0.1:7860/experiments)能逐题对照不同版本的回答。试着切到长文选段，改变两首诗的位置，或在 LoRA 选诗中调换候选顺序。页面展示固定的实验记录，无需调用生成模型。

如需明确关闭所有生成请求，可运行 `python -m scripts.project serve --offline --port 17860`，再打开[离线查诗页](http://127.0.0.1:17860/)。此模式只在本机读取已准备的索引。可以浏览候选，核对作者和接句，也可以逐题查看保存的实验。网页不提供长文比较入口，原始出处链接需要网络。

## 打开完整的生成与长文比较

本组实测使用本机运行的 [Ollama](https://ollama.com/download)，模型为 [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)。在一个终端单独启动生成后端，保留窗口。按 [上下文设置](https://docs.ollama.com/context-length) 将窗口设为 40,960，留出 35K 输入及生成空间。如果桌面客户端已占用默认端口，可在客户端设置相同的上下文长度，或为单独实例设置其他回环端口。

```sh
# Linux / macOS
OLLAMA_CONTEXT_LENGTH=40960 ollama serve
```

```powershell
# Windows PowerShell
$env:OLLAMA_CONTEXT_LENGTH = "40960"
ollama serve
```

在另一个终端拉取模型，配置问答服务地址，再启动网页。若原有问答服务仍在运行，先结束自己启动的那一个。服务默认只在本机监听。

```sh
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

```sh
# Linux / macOS
TANGRAG_API_BASE=http://127.0.0.1:11434/v1 python -m scripts.project serve
```

```powershell
# Windows PowerShell
$env:TANGRAG_API_BASE = "http://127.0.0.1:11434/v1"
python -m scripts.project serve
```

程序也支持自有、无需 API Key 的 Chat Completions 后端，使用 `TANGRAG_API_BASE` 选择含 `/v1` 的地址，默认 `http://127.0.0.1:8000/v1`。通过 `TANGRAG_MODEL` 设置模型名。完整功能需要 [JSON Schema 结构化输出](https://docs.ollama.com/capabilities/structured-outputs) 和返回真实用量的接口。选段、复核、解读分别记录 token 数。使用其他分词器时，`TANGRAG_TOKENIZER` 指向含 `tokenizer.json` 的文件夹。模型加载和显存占用随设备和后端配置变化，录屏中的等待时间已缩短。

## 试问与复测

| 要做什么 | 输入 |
| --- | --- |
| 凭画面找诗 | 开头是炉子里的香烟浓得快成了云，后面一边写蝴蝶围着花飞，一边写成对的鸳鸯游出水纹。求这首诗的出处。 |
| 检查是否属于同一首 | “孤舟蓑笠翁”和“清泉石上流”出自同一首诗吗？ |
| 连续接句 | 王维《山居秋暝》里，“明月松间照”的下一句是什么？接着单独问“再下一句呢？” |
| 查多个词 | 找一首原文里同时有“松间”和“石上”的诗。 |
| 选择同名作品 | 《登鹳雀楼》的第一句是什么？ |
| 比较诗意 | 勾选“长上下文比较”后，输入“比较柳宗元《江雪》和王维《山居秋暝》中的山水意象，并引用原文。” |

以下命令在另外一个已激活的终端中运行。生成类 CLI 需要与网页设置相同的模型环境变量。评测输出请选择尚不存在的路径。默认归档的 12,000 首诗使用同一固定清单，改用其他语料后不能套用原有的题目编号。

```sh
python -m tangrag ask --no-generation --question "柳宗元《江雪》的原文"
python -m tangrag ask --strategy passage --question "下雪时有个老人在江上独自钓鱼，想找这首诗。"
python -m tangrag ask-long --question "比较柳宗元《江雪》和王维《山居秋暝》中的山水意象"
python -m scripts.project verify
python -m scripts.check_service --output runtime/acceptance.json
python -m scripts.build_offline --output runtime/reader.html
python -m scripts.build_study --output runtime/experiments.html
```

- `verify` 只查缓存、复算随仓库保存的实验并运行单元测试，无需启动大模型。最后两条命令分别制作离线读本和实验对照页，浏览器直接支持检索、接句或逐题查看，模型回答是已记录的例子。
- `check_service` 访问已启动的服务，包含 8 个典型问题、114 轮多轮对话、56 道多词查询和 36 道原句核验。仅有诗库时可加 `--offline` 跳过两个依赖模型的例子，`--quick` 只做示例。切换主机端口时使用 `--base-url http://127.0.0.1:端口`。
- 对话接口为 `POST /api/chat`。第一轮只需传 `{"question":"柳宗元《江雪》首句","strategy":"passage"}`。下一轮带上服务返回的 `session_id`，选同名诗再带 `selected_id`。需要长文比较时设置 `long_context` 为 `true`。会话只留在服务内存，最多保留最近创建的 200 个会话，每个保留最后 8 个用户问题。刷新或重启后可新建对话。
- 自定义 `TANGRAG_ROOT` 可改变数据、模型和运行结果存放目录，请在下载、建库和运行时保持一致。网页、固定测试题、校验清单和随附结果始终从代码目录读取。临时评测结果不会覆盖固定实验。
- [逐项运行说明](REPRODUCE.md)给出了各题组、训练与推理、检查命令、资源要求和指标定义。旧版的 `prepare-sft` 只做抽取示范，正式 LoRA 实验使用 `scripts.train_selector`。

## 项目内容

| 目录 | 内容 |
| --- | --- |
| `data/` | 语料清单、来源许可，本地生成的原文与索引 |
| `tangrag/` | 检索、核验、会话、长文比较、FastAPI 与命令行 |
| `static/` | 网页界面、可离线运行的阅读器模板 |
| `scripts/` | 下载、复现、训练、评测、制图和演示录制 |
| `tests/` | 单元测试、索引一致性和真实检索测试 |
| `evaluation/` | 冻结题集、逐题记录、用量和实际输出 |
| `reports/` | 正式报告、截图、曲线和演示视频，早期报告只作历史记录 |
| `experiments/selector/` | 候选选择实验说明与 LoRA 增量参数 |

诗文来自固定版本 [chinese-poetry](https://github.com/chinese-poetry/chinese-poetry/tree/b8594f81a89752241442f2ce267d6f66f96704ee)，保留[语料许可](data/SOURCE-LICENSE)。检索使用 [BGE-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5) 和 [BGE reranker](https://huggingface.co/BAAI/bge-reranker-base)。小模型实验基于 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)，附其[许可证](experiments/selector/LICENSE)。仓库不包含原始大模型、整库索引、SSH 配置或私有后端地址。
