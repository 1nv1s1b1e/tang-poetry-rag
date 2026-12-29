# 唐诗候选出处选择实验

这项实验考查模型能否从四首候选作品里选出同时满足要求的一首。找不到符合条件的作品时应输出 0。网页核验完整原句时直接查原文索引，画面描述和诗意比较仍使用 Qwen3-4B。小模型实验单独运行。

## 直接复测公开的权重

在项目根目录完成 [基础环境和语料准备](../../README.md) 后，使用支持 BF16 的一张 CUDA 卡。另建训练环境可避免影响日常演示。实测环境为 Python 3.11.16、PyTorch 2.14.0+cu130、Transformers 5.8.0、PEFT 0.18.1 和 NVIDIA L40S。按机器的 CUDA 版本先安装适用的 PyTorch，然后安装这里的训练依赖。

```sh
python -m pip install -r experiments/selector/requirements.txt
python -m scripts.download_selector
python -m scripts.replay_selector --output runtime/adapter-replay.json
```

[原始模型](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) 的权重约 1.50 GB，下载脚本核对固定版本和 SHA256。这个目录只附本组训练得到的 LoRA 增量参数、配置和原模型许可证。默认使用预先指定的第一组随机种子，权重 SHA256 为 `e2546a3e69e309c74e1c1a9cc3d861139b769dd1a751b7047e1ab4ad8756a8ee`。复测脚本会分别计算原模型和挂载增量参数的模型在 192 道合成题和 36 道自然问法上的成绩。

## 从头训练

```sh
python -m scripts.train_selector --output runtime/smoke --smoke --epochs 1
python -m scripts.train_selector --output runtime/lora-a --train-seed 20261229
python -m scripts.train_selector --output runtime/lora-b --train-seed 20261230
python -m scripts.train_selector --output runtime/lora-c --train-seed 20261231
python -m scripts.stress_selector --runs runtime/lora-a runtime/lora-b runtime/lora-c --output runtime/rotations
python -m scripts.verify_attribution
```

每个训练目录中都包含合成题、训练损失、验证记录、选中的适配器和逐题测试结果。请给新实验指定新目录。最后一条命令只读取本项目的实验记录，复算公开表格并核对数据划分、适配器校验和，不加载 GPU 模型。

## 数据划分与评分

先从 12,000 首诗中排除当时已有的 229 个评测作品 ID 和同名诗，再筛出两到四联、正文格式规整、不含重复原句的诗。训练、验证、测试的题目分别为 768、96、192 道，每题四首作品，合计 4,224 首，题间不复用作品。每题的四位作者不同。抽取同诗两句、作者和诗句、题名和诗句三种题型，各半有解。负例把另一首诗的句子或元数据拼进问题。合成测试时换了问句模板。另设的 36 道验收题后于训练编写，也排除了这 4,224 首作品。模型在预训练时是否接触过原诗未知。

每条问题与四首原诗构成一个上下文。对话模板使用非思考模式。训练仅监督第一个回答 token，损失在整个词表上计算。推理只比较 0、1、2、3、4 五个编号对应的 logit。批量 4，累积 4 次，学习率 0.0002，AdamW，权重衰减 0.01，梯度裁剪 1.0。只训练 q_proj 和 v_proj 的 LoRA 参数，秩为 8，alpha 为 16，dropout 为 0.05。共训练 3 轮，按验证集正确数选轮次，相同选较早者。测试前重新加载基座，关闭适配器后再次核对验证预测。种子影响训练顺序和初始化，数据划分固定。GPU 内核和依赖版本的差异可能影响结果。

| 测试方式 | 原始 0.6B | A | B | C | 已解析条件的精确匹配 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 四候选合成题 | 28/192 | 192/192 | 188/192 | 192/192 | 192/192 |
| 候选顺序循环左移一位 | 27/192 | 191/192 | 187/192 | 190/192 | 192/192 |
| 移去正确候选 | 0/96 | 93/96 | 96/96 | 94/96 | 96/96 |
| 36 道自然问法，固定顺序 | 4/36 | 34/36 | 31/36 | 35/36 | 36/36 |
| 同一问题四种顺序全对 | 0/36 | 33/36 | 27/36 | 31/36 | 36/36 |

最后一列利用出题时已知的作者、题名和引句字段直接匹配四首原诗，表示已知结构化条件时的上限。模型输入的是自然语言问题。36 题的候选是根据实际出处构造的，包含对应原诗和相似干扰项，不能据此推断端到端检索的成绩。

原模型在合成测试中有 181 次选了第一首，单独用“全部选 0”的策略也能答对一半。微调后的提升包含了对编号格式和拒答规则的学习。移去证据后 A 组仍有 3 次误选，B 组在自然问法上误选 1 道负例。可确定的原句问题优先逐字核对，更方便复核。

[训练记录 A](../../evaluation/iteration8-lora-a.json) · [B](../../evaluation/iteration8-lora-b.json) · [C](../../evaluation/iteration8-lora-c.json) · [换序与移除证据](../../evaluation/iteration8-selector-checks.json)
