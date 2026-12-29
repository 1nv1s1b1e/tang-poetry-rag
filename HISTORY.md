# 迭代记录

本地独立课程项目。普通问答支持原文检索、同名消歧、多轮作品选择、来源引用和生成失败时抽取回退。本页保留第三至第八次的开发说明。最终运行方式见 [README](README.md)，前两次实验来源见 [归档说明](PROVENANCE.md)。

## 第八次迭代 v0.8.0

“孤舟蓑笠翁”和“清泉石上流”都是原句。放在一起问，先检查它们能否出现在同一首诗里。若题名、作者或原句对不上，网页说明哪项不符，并把能查到的真实出处单列在下面，可以点进原作继续读。

![核对两句诗的实际出处](reports/iteration8-corrections.png)

在未参与调试的 36 道题中，两版都能找到 18 道正例的出处。对另外 18 道错配题，旧版明确指出 6 道不符，新版指出全部 18 道并列出实际来源。该测试只覆盖有引号的完整原句和给定的三种题型。系统按当前诗库的文本判断，异文或模糊描述需要另行核实。

```sh
python -m tangrag ask --question "“孤舟蓑笠翁”和“清泉石上流”出自同一首诗吗？"
python -m scripts.verify_attribution
python -m scripts.evaluate_attribution --suite final --output runtime/attribution-final.json
```

第三条命令连接正在运行的本地网页服务。另有 [LoRA 微调与测试说明](experiments/selector/README.md)，附训练代码、三次实验记录和一组可重放的增量权重。网页查原句使用全库逐字核对，生成与解释沿用 Qwen3-4B。微调针对独立的候选选择任务，两种评测分开记录。

[36 道验收题](evaluation/attribution-final.json) · [网页逐题回答](evaluation/iteration8-final-v8.json) · [结果与限制](VALIDATION.md)

## 第七次迭代 v0.7.0

如果记得“炉里的香烟像云，蝴蝶绕花飞，成双的鸳鸯在水里游”，可以用网页上的“分联检索与重排”查找温庭筠的《博山》。线索分散在两联，展开出处能同时看到对应的诗句。

![用香烟、蝴蝶、鸳鸯定位到温庭筠《博山》](reports/iteration7-boshan.png)

建好基础索引后，运行以下命令生成段落向量。沿用原来的 12,000 首诗和作品编号。新增的 56,236 个段落用于检索和定位，页面上仍能查看完整原诗。

```sh
python -m scripts.download_reranker
python -m tangrag passages
python -m tangrag ask --strategy passage --question "开头是炉子里的香烟浓得快成了云，后面一边写蝴蝶围着花飞，一边写成对的鸳鸯游出水纹。求这首诗的出处。"
python -m scripts.evaluate_passages --suite blind --output runtime/multi-blind.json
python -m scripts.verify_passages
```

在同一批 36 道多线索新题上，前五首里能找到目标的由 35 道增至 36 道，直接答对出处的由 32 道增至 34 道。标齐所有指定原文的有 32 道。前一版一次只标一联，无法标全这些跨联问题。检索中位耗时从 413 毫秒增加到 852 毫秒。没有配置段落索引时网页仍可用原来的方法。

[题目与段号](evaluation/scene-multi-blind.json) · [逐题回复](evaluation/iteration7-blind.json) · [开发集与测试集说明](VALIDATION.md) · [曲线](reports/iteration7-evidence.png)

## 第六次迭代 v0.6.0

打开网页，点《山居秋暝》下的“接着往下读一句”。读到“竹喧歸浣女”后，可以再问“下一句呢”，或在原文中点选另一句接着读。问作者时保留阅读位置，换诗、选同名作品和新建对话会分别处理。引用区标出的是当前这一句，点“查看原始记录”可以回到原始文件。

![从第五句读到第六句](reports/iteration6-read.png)

| 对话组 | 第五版答对轮数 | 第六版答对轮数 | 第六版全程答对的会话 |
|---|---:|---:|---:|
| 开发题 | 20/47 | 47/47 | 12/12 |
| 补充口语问法，已用于改规则 | 7/33 | 33/33 | 7/7 |
| 最后固定的 8 首新诗 | 8/34 | 34/34 | 8/8 |

这些问题考查接句、出处、作者、同名选择、首末句边界和缺少起点时的澄清。单句按原文核对，诗意解读另行检查。[接句曲线](reports/iteration6-dialogue.png) · [独立对话题](evaluation/dialogue-audit.json) · [逐轮结果](evaluation/iteration6-audit-v6.json) · [手机页面](reports/iteration6-mobile.png) · [实验说明](VALIDATION.md)

启动方法见[安装与运行](README.md)。网页里的“长上下文比较”还要为服务进程设置 `TANGRAG_TOKENIZER`，值为存有 `tokenizer.json` 的目录。生成后端需支持 JSON Schema，建议上下文至少 40,960 个 token。点示例“比较柳宗元《江雪》和王维《山居秋暝》中的山水意象，并引用原文”，发送后可以展开两首原诗。页面分别显示选段和解读的输入长度。[网页比较截图](reports/iteration6-compare.png) · [后端用量和出处](evaluation/iteration6-web-comparison.json)

有本地索引后可运行以下检查。前两条无须生成模型。后两条连接本机 7860 端口的网页服务，重复运行请更换输出文件名。加 `--strategy rerank` 可复测网页安装重排模型后的默认设置。

```sh
python -m unittest discover -s tests
python -m scripts.verify_dialogue
python -m scripts.evaluate_dialogue --suite cases --output runtime/dialogue-dev.json
python -m scripts.evaluate_dialogue --suite audit --output runtime/dialogue-audit.json
```

直接调用 `POST /api/chat` 时，第一轮发送 `{"question":"柳宗元《江雪》的第一句"}`，之后把返回的 `session_id` 随问题发回。点选同名作品时传候选的 `selected_id`。发起比较时设 `long_context` 为 `true` 并在同一条问题中给出两到四个诗名。服务只保留最近创建的 200 个会话，重启或新开网页后从新会话开始。

## 第五次迭代 v0.5.0

只记得“雨点打在枯荷上”时，选网页的“原诗重排”，模型从前五首候选里选作品和原文段号。网页按这两个编号显示原诗，点开出处就能看见所选的一联。这个功能需要支持 JSON Schema 结构化输出的生成后端，连不上时仍可点选候选。

明确要求几个词同时出现时，给每个词加引号。例如“找一首原文里同时有‘松间’和‘石上’的诗”。程序直接查 12,000 首正文，题名和作者不作为词语命中。支持 2 到 6 个中文词，简繁归一，最多列前 5 首。单个词需要完整落在一句内，不处理同义改写。没有命中只说明当前诗库里未找到。

![展开出处核对原诗](reports/iteration5-source.png)

```sh
python -m tangrag ask --question "找一首同时写有“温泉”和“客舍”的诗"
python -m scripts.compare_retrieval --rerank --answers --split audit --output runtime/audit.json
python -m scripts.evaluate_terms --base-url http://127.0.0.1:7860 --output runtime/terms.json
python -m scripts.verify_evidence
```

设好 `TANGRAG_TOKENIZER` 后，可以在命令行比较两到四首指定作品。用书名号标出题目，遇到同名诗请在题目前写明作者。

```sh
python -m tangrag ask-long --question "请比较柳宗元江雪和王维山居秋暝中的山水意象，并引用原文"
```

这次先从 35,532 个输入 token 中选出各诗的段号，再把两联交给模型写一段解读。两次的用量分开记录。[长上下文实测](evaluation/iteration5-comparison.json) · [24 道新题](evaluation/scene-audit.json) · [回答和出处](evaluation/iteration5-audit-v5.json) · [多词查找示例](reports/iteration5-terms.png) · [复核说明](VALIDATION.md)

## 第四次迭代 v0.4.0

遇到只记得画面的问题，先取第三版混合检索和向量检索各 20 首、BM25 前 10 首，去重后最多 50 首。再用 [BGE reranker](https://huggingface.co/BAAI/bge-reranker-base) 把问题和每首候选诗放在一起打分。问句里已有明确题名或完整的五字以上诗句时，直接用第三版的排名。重排只改变候选顺序。回答仍用原索引里的诗文和来源。

安装基础依赖、模型和索引后，再按需下载约 296 MB 的重排模型文件。下载器从 [固定版本的量化导出](https://huggingface.co/Xenova/bge-reranker-base/tree/280bcc27a84e0b898c251e06fddb25171bd9b101) 获取文件并核对 SHA256。网页检测到文件后默认选择“原诗重排”，没有安装时用第三版混合检索。命令行可显式选择 `--strategy rerank`。

```sh
python -m scripts.download_reranker
python -m tangrag ask --strategy rerank --question "雨过天晴，湖边山杏开得像零星的红点，新绿的水草在湖面上却连成一片。谁写过这样的春景？"
python -m scripts.compare_retrieval --rerank --output runtime/ranking.json
python -m scripts.compare_retrieval --rerank --answers --output runtime/answers.json
```

| 问题 | 首位命中，第三版 → 第四版 | 前五命中，第三版 → 第四版 |
|---|---:|---:|
| 12 道原开发题 | 11 → 12 | 12 → 12 |
| 24 道原画面题 | 15 → 19 | 19 → 22 |
| 36 道新画面题 | 25 → 30 | 30 → 31 |

![两种检索方式的命中数与耗时](reports/iteration4-ranking.png)

新题里有六道升到第一，一道跌出第一。第三版和第四版单题检索中位耗时分别为 30.04 ms 和 389.50 ms。另一次接入同一模型的问答实验中，明确作答且引用了目标作品的题从 11 道增至 16 道。第四版仍有 19 道只返回候选，找到了诗也可能卡在引用校验这一步。

[36 道新题](evaluation/scene-holdout.json) · [检索排名与计时](evaluation/iteration4-ranking.json) · [回答和出处](evaluation/iteration4-answers.json) · [实验设置](VALIDATION.md)

## 第三次迭代 v0.3.0

在网页上试试“一位老人独自在下雪的江面上钓鱼，这是哪首唐诗？”。第二版混合检索把《江雪》排在第 10 位，第三版排在第 1 位。模型生成的引文未通过核对时，网页列出五首候选作品。点选《江雪》后，可以直接问“最后一句是什么？”，再展开出处核对原文。

[候选列表](reports/iteration3-candidates.png) · [点选和追问](reports/iteration3-followup.png) · [24 道新题](evaluation/scene-queries.json) · [两组逐题结果](evaluation/iteration3-comparison.json)

| 题组 | 混合检索 | 首位命中 | 前五命中 | 明确作答并引用目标作品 | 引用 F1 |
|---|---|---:|---:|---:|---:|
| 12 道开发题 | 第二版 | 10/12 | 11/12 | 10/12 | 91.7% |
| 12 道开发题 | 第三版 | 11/12 | 12/12 | 10/12 | 100.0% |
| 24 道画面描述题 | 第二版 | 14/24 | 17/24 | 10/24 | 58.3% |
| 24 道画面描述题 | 第三版 | 15/24 | 19/24 | 12/24 | 66.7% |

![24 道新题的前 K 名命中数](reports/iteration3-retrieval.png)

第二版对向量和 BM25 各取前 100 名，使用相同权重的倒数排名融合（RRF），平滑常数为 60。第三版遇到明确的诗名或至少五个字的完整诗句时沿用这个方法。其余问题若向量相似度第 1 名和第 5 名相差至少 0.02，就把平滑常数降到 1，让靠前的名次更有分量，同时把 BM25 的权重降到 0.25。两种方法都保留原有的题名、作者和整句加分。

参数通过原 12 题选定。另从同一诗库选出 24 首不同的诗，根据原诗编写描述题，先固定问题和标准出处，再对两版跑相同的题。新题与开发题的目标作品没有重合。遇到同一意境可能对应多首诗时，表格按预先指定的作品 ID 判分。新题里有三首诗升到首位，另有《南湖早春》和《客至》从第一退到第二和第五。

引用 F1 沿用前两版的计算方法，会计入标为不确定的候选引文。“明确作答并引用目标作品”只统计回答状态为 `answered` 且引用命中标准作品的题，统计时没有模拟用户点选。表中两版都使用本轮重跑的结果。

### 怎么复测

完成安装和建库后，在项目根目录执行。单独比较检索只需已有的本地索引，带 `--answers` 时需要启动兼容的模型服务。

```sh
python -m tangrag ask --strategy hybrid_v2 --no-generation --question "一位老人独自在下雪的江面上钓鱼，这是哪首唐诗？"
python -m tangrag ask --strategy hybrid --no-generation --question "一位老人独自在下雪的江面上钓鱼，这是哪首唐诗？"
python -m scripts.compare_retrieval
python -m scripts.compare_retrieval --answers --output runtime/week3-answers.json
```

默认输出 `runtime/compare-retrieval.json`。用 `--split dev` 或 `--split scene` 可以只跑一组。自定义输出请使用新文件名。绘图可选安装 Matplotlib 和中文字体（微软雅黑、思源黑体或黑体），再运行 `python scripts/plot_retrieval.py`，默认读取随仓库提供的第三版评测结果。复测细节见 [VALIDATION.md](VALIDATION.md)。
