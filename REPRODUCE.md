# 从源码复现实验

[项目首页](README.md)给出安装和启动方法。[最终报告](reports/SZ2616086-袁明宇-01-NLP.md)说明为什么做这些实验，[逐项复核](VALIDATION.md)保留各次迭代的分数和失败例子。下面所有命令从项目根目录执行。每轮推理请换一个新输出文件名，实验脚本不会覆盖已有结果。

## 按可用设备选择运行方式

| 想检查的内容 | 先准备什么 | 执行入口 |
| --- | --- | --- |
| 数据和索引能否重建 | Python 3.11–3.13、网络或核验过的下载缓存 | `python -m scripts.project setup` |
| 报告中的分数如何得到 | 上一步生成的索引，CPU 即可 | `python -m scripts.project verify` |
| 原句、作者、接句和同名消歧 | 启动 FastAPI，无需单独下载生成模型 | `python -m scripts.check_service --offline --output runtime/offline.json` |
| 看图景找诗、长文比较、全部接口 | 按首页配置模型和 40,960 上下文，启动 FastAPI | `python -m scripts.check_service --output runtime/service.json` |
| 同题比较和长文位置实验 | 索引和生成后端，环境变量与服务一致 | 本页的画面题和长文实验命令 |
| 重新加载微调权重或重训 | 单独的 CUDA 训练环境，约 1.50 GB 的基座 | [LoRA 训练手册](experiments/selector/README.md) |

可在[独立仓库的 v1.0.0](https://github.com/1nv1s1b1e/tang-poetry-rag/tree/v1.0.0) 下载压缩包，也可直接在课程提交的 `code` 目录运行。安装前先创建并激活虚拟环境。若使用 `TANGRAG_ROOT`，请把它设成固定绝对路径，各终端保持一致。历史题目和归档记录从代码目录读取。

```sh
python -m pip install -r requirements.txt
python -m scripts.project setup
python -m scripts.project verify
python -m scripts.project serve
```

服务默认仅监听 [127.0.0.1:7860](http://127.0.0.1:7860/)。访问 [索引状态](http://127.0.0.1:7860/health)、[生成后端](http://127.0.0.1:7860/model-health) 和 [API 文档](http://127.0.0.1:7860/docs)。正式网页使用分联检索，直接调用接口时记得传 `"strategy":"passage"`。生成服务没有响应时，精确核对、接句和浏览原文仍可用。多轮状态在内存中，重启服务会清空。

## 材料和环境

[诗集版本](https://github.com/chinese-poetry/chinese-poetry/tree/b8594f81a89752241442f2ce267d6f66f96704ee)固定到一个提交。58 份 JSON、诗集许可、6 个编码器文件、重排模型的 2 个文件和分词器共 68 项。下载脚本先检查本地缓存，遇到损坏的文件时只在新文件校验通过后才替换。离线时可用 `python -m scripts.project setup --offline`。它只禁止下载，仍会重建索引。只检查缓存请用 `python download.py --long-context --rerank --offline`。

以下四条命令等同于分别执行准备步骤。第一次建库完成后，Windows 独立数据目录约 514 MiB，不含 Python 环境、生成模型和训练基座。

```sh
python download.py --long-context --rerank
python -m tangrag ingest --limit 12000
python -m tangrag index
python -m tangrag passages
```

| 本组实测 | 环境或校验值 |
| --- | --- |
| 服务器 | Linux、Python 3.11.16、NumPy 2.4.6、SciPy 1.17.1、FastAPI 0.141.1、Uvicorn 0.54.0 |
| 本地重建 | Windows、Python 3.13.9、NumPy 2.6.0、SciPy 1.18.1、FastAPI 0.170.3、Uvicorn 0.58.0 |
| 两端共用 | ONNX Runtime 1.23.2、tokenizers 0.22.2、OpenCC Python Reimplemented 0.1.7、requests 2.34.2 |
| 生成服务 | Ollama 0.18.3、Qwen3-4B-Instruct-2507 Q4_K_M、温度 0、上下文 40,960，RTX PRO 6000 Blackwell Server Edition |
| 所用模型摘要 | `0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0` |
| 诗库文件 SHA256 | `a7d4c61d1edc18610d97dc92300baf19208748f755b89596edae1e1d45f8728d` |
| 分联向量 SHA256 | `e2373c27e7be155139136991f5a4d04044f945e427306abff6268bb52cdeea70` |

服务器加载生成模型时，后端报告占用约 8.49 GiB 显存。该数值随上下文和推理配置变化。训练使用另一张 L40S，详见[训练记录](evaluation/iteration8-lora-a.json)。摘要可从本机 Ollama 的 `/api/ps` 读取。不同后端或量化版本可能给出不同的段号、用时或解读。Linux 和 Windows 此次构建出的 12,000 首诗、整诗向量、分联向量相同。BM25 的压缩文件按矩阵维度、非零项和三个数组核对，压缩容器本身会受依赖版本影响。

## 只在本地检查已有结果

`python -m scripts.project verify` 依次做缓存校验、六组离线复算和测试发现。也可以按下列命令单独运行。请保留 Python 的断言检查。它们不会重新训练、请求模型或向网页发送问题。

```sh
python -m scripts.verify_archives
python -m scripts.verify_evidence
python -m scripts.verify_dialogue
python -m scripts.verify_passages
python -m scripts.verify_attribution
python -m scripts.verify_final
python -m unittest discover -s tests
```

核对包括原诗作者、题名、整篇正文、行号和记录编号。对每道题，按保存的回答复算得分。微调部分还会重新生成划分，检查候选作品是否交叉，并核对随附适配器。最终版的长文测试会核对短复核输入哈希、证据段落、逐次 token 用量和汇总结果。

要主动禁止请求生成模型，在已建好索引的环境运行 `python -m scripts.project serve --offline --port 17860`，然后在另一个终端执行 `python -m scripts.check_service --offline --base-url http://127.0.0.1:17860 --output runtime/offline-17860.json`。前一个 `--offline` 禁止生成，后一个让验收跳过依赖模型的示例。

## 比较画面题的检索和生成

前两条只做排序。第三条同时调用模型。84 道旧题用于调整方法，36 道多线索题在第七版首次测试。想还原当时的提问识别逻辑，请使用 [v0.7.0](https://github.com/1nv1s1b1e/tang-poetry-rag/tree/v0.7.0) 运行第三条。项目页的 `setup` 命令从 v1.0.0 开始提供，旧版本可在单独目录直接复用已建好索引的 `TANGRAG_ROOT`。

```sh
python -m scripts.evaluate_passages --suite dev --ranking-only --output runtime/old-ranks.json
python -m scripts.evaluate_passages --suite blind --ranking-only --output runtime/new-ranks.json
python -m scripts.evaluate_passages --suite blind --output runtime/new-answers.json
```

最终版复用这 36 题做模型对照，题目已知。两种生成提示都允许填空，每道题轮换三个系统的执行顺序。第一轮要求生成原诗一联。有些回答连引几联，旧字段 `verifiable` 要求整段返回值恰好等于诗集的一段，网页端还抽取了主联。两侧格式不同，因此保留原值仅供诊断。`unsupported` 也包含长度和格式不符，不能拿来当幻觉率。

第二轮将两组生成提示改为一至四联。有候选的两种方案使用同一组五首诗的相同窗口。网页模型选择候选序号和主联，程序补上其他线索对应的诗联，最多四联。它可能比直接生成少答或多引。检查整段回答要用 `audit_quotes`。它把题名、作者和作品编号先核对，再检查所有引句。句界按标点拆分，分别记录逐字相同和简繁归一后的命中。必要证据按完整原联计分，可不连续，半联不能代替整联。

```sh
python -m scripts.compare_grounding --output runtime/one.json
python -m scripts.audit_quotes --source runtime/one.json --output runtime/one-lines.json
python -m scripts.compare_grounding --multi --output runtime/many.json
python -m scripts.audit_quotes --source runtime/many.json --output runtime/many-lines.json
python -m scripts.audit_quotes --source runtime/many.json --normalize-passages --output runtime/many-simplified.json
```

两个生成实验都可先加 `--smoke` 试两题，整套评分需要跑完 36 题。比较前请固定后端、量化和温度。多线索题的排名指标取前 k 首内是否有目标作品。出处 F1 为每题两个作品编号集合交集大小的两倍，除以两集合大小之和后做宏平均。直接答对还要求状态为已回答。标全指所有预先记录的必要联都被引用，另列多引数。多个指标回答不同问题。

## 多轮对话、作者核验和拒答

在另一个终端执行。`check_service` 一次覆盖三组连续对话、三批多词检索、36 道出处题和 8 个网页示例。`--quick` 只看示例。逐题复跑可用下面的其他命令。独立的 `evaluate_terms` 沿用早期的 `rerank` 设置，最终网页验收统一指定 `passage`。

```sh
python -m scripts.check_service --output runtime/all.json
python -m scripts.evaluate_dialogue --suite audit --strategy passage --output runtime/continuations.json
python -m scripts.evaluate_terms --base-url http://127.0.0.1:7860 --extra terms-check --output runtime/terms.json
python -m scripts.evaluate_attribution --suite final --output runtime/quotes.json
```

对话还可选 `cases`、`transfer`，多词还可不带 `--extra` 或选 `terms-holdout`。复现作者和题名前后的差别时，分别用 [第七版](https://github.com/1nv1s1b1e/tang-poetry-rag/tree/v0.7.0) 和 [第八版](https://github.com/1nv1s1b1e/tang-poetry-rag/tree/v0.8.0) 的 `python -m tangrag serve --port 7860` 启动服务，然后从当前版目录运行同一个评测脚本。正例要求明确作答、引用集合正确。负例要求明确拒绝错误前提且无确认引用，真实出处的纠正另查。引用型幻觉率仅统计直接作答里，至少一个引用不含任何所问原句的比例。

## 把同一对诗放在不同位置

选段之前先确定作者和题名。短输入只放指定作品。长输入按固定种子 20261229 打乱干扰作品，每题在开头、中间和末尾各测一遍。普通排版与标记版只改变目标边界。同一对诗的三次放置存在关联。比较时保留逐个位置的结果，不把它们当成三道新题。

```sh
python -m scripts.evaluate_long_pairs --suite pairs --output runtime/baseline.json
python -m scripts.evaluate_long_pairs --suite transfer --review --legacy-guard --output runtime/pilot.json
python -m scripts.evaluate_long_pairs --suite transfer --review --output runtime/reviewed.json
python -m scripts.evaluate_long_pairs --suite transfer --review --retry-reading --output runtime/reading.json
python -m scripts.accept_long --output runtime/acceptance.json
python -m scripts.accept_long --check-terms --output runtime/term-review.json
python -m scripts.accept_long --suite fresh --check-terms --output runtime/fresh.json
python -m scripts.check_fresh --output runtime/fresh-web.json
```

前四条是开发时的两组题。`--legacy-guard` 恢复早期严格拦截引号的选项。`--retry-reading` 允许解读未通过检查时再改述一次。三条 `accept_long` 分别对应首次验收、看过错例后的回归和更换作品后的新题。`--check-terms` 只在题面明确要求某个词、每首各有唯一命中且复核已给出有效选择时检查段号。短输入的对照不使用这个补充规则。最后一条需要同时启动网页服务。它只发送新题的提问、检索方式和长文开关，由同一个接口自行定位作品、构造上下文并回答。

位置实验的记录包含初选 `trace.initial`、短复核 `trace.reviewed` 和最终 `passage_ids`。早期基线 `final-long-baseline.json` 只保存了最终段号和输出，没有这两项过程记录。网页归档 `final-fresh-web.json` 将两次选段保存在 `rows[].answer.selection_trace`，显示的段号见 `rows[].answer.references[].evidence_indices`。

超长输入仅按模型后端报告的首次 `usage.prompt_tokens` 判断，单独列出的复核和解读开销不计入。`complete` 计两首都选对、原句能回查且解读通过格式检查的次数，不评价诗意解读是否准确。已指定作品的定位与开放式检索分开评估。

## 图表、离线读本和演示

生成图表需要 Matplotlib 和中文字体。下面的绘图命令会重写 `reports` 中对应的图片。图中数字来自仓库的固定 JSON。离线读本包含原文、简体查询字段、三条录制的回答和诗集许可。查找与接句在浏览器内完成，对照回放不调用模型。

```sh
python -m pip install matplotlib==3.11.0
python -m scripts.plot_passages
python -m scripts.plot_attribution
python -m scripts.plot_long
python -m scripts.build_offline --output runtime/reader.html
python -m scripts.build_study --output runtime/experiments.html
```

把生成的两个 HTML 放在本地，直接双击即可使用。读本中可以查诗、接句，实验对照页可以按题目筛选回答，切换目标位置或候选顺序。只有打开原始出处或 GitHub 记录需要联网。服务运行时同一份对照页也可通过 [/experiments](http://127.0.0.1:7860/experiments) 打开。

录屏需要运行完整问答服务，另装 Playwright、Chromium 和带 libass、libx264 的 FFmpeg。每次录制选一个空的新目录。剪辑只压缩较长的等待片段，输出带字幕的 MP4 和独立的 SRT 文本。Linux 可给剪辑命令加 `--font "Noto Sans CJK SC"`，Windows 默认使用微软雅黑。

```sh
python -m pip install playwright==1.58.0
python -m playwright install chromium
python -m scripts.capture_demo --record --output runtime/recording
python -m scripts.finish_demo --folder runtime/recording --output runtime/demo.mp4
```

如果生成后端断开，先访问 `/model-health` 确认模型名称，再用 `python -m scripts.check_service --quick --output runtime/quick.json` 做一次真实请求。只有选段用量超过 32,768、引用原文对应且解读通过检查，长文示例才算通过。服务端串行处理请求，课堂展示时请避开训练和批量评测。
