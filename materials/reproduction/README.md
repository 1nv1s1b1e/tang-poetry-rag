# 同一个种子再训练一次，会选出相同的诗吗？

在 [v1.0.0](https://github.com/1nv1s1b1e/tang-poetry-rag/tree/v1.0.0) 中，我们发布了 Qwen3-0.6B 候选选择实验的 A 组 LoRA 权重。结课材料整理完以后，又做了两项检查。一次直接加载这份权重，一次在独立的数据目录里重建索引，从同一个原始模型重新训练。两种检查的结果有一点差别。

| 核对项目 | A 组原始实验 | 重新加载已发布权重 | 相同种子重新训练 |
| --- | ---: | ---: | ---: |
| 三轮验证集答对数，每轮 96 题 | 93、96、96 | 未重训 | 92、96、96 |
| 按验证集选择的轮次 | 第 2 轮 | 使用发布的第 2 轮 | 第 2 轮 |
| 合成测试题 | 192/192 | 192/192 | 192/192 |
| 给定四候选的自然问法 | 34/36 | 34/36 | 33/36 |

第一次检查中，基座和挂载 LoRA 后的模型在两个测试集上逐题预测都与原记录一致。第二次检查中，三轮的训练损失与最初有差异，最终保存的适配器字节也不同。重新训练后，192 道合成题逐项一致，36 道自然问法中有一题从选中正确作品变成了选 0。

## 哪道题变了？

第 36 题问“薄田供岁酒”和“山厨夜火深”是否摘自同一首诗。第四个候选是钱起的[《岁暇题茅茨》](https://github.com/chinese-poetry/chinese-poetry/blob/b8594f81a89752241442f2ce267d6f66f96704ee/%E5%85%A8%E5%94%90%E8%AF%97/poet.tang.12000.json#L3618)。第二联和第三联分别有这两句。

> 薄田供歲酒，喬木待新禽。
>
> 溪路春雲重，山廚夜火深。

原 A 组和重新加载的模型都选了 4，重训模型选了 0。比较预测只看第一个编号，候选顺序相同。测试 JSON 中题号从 0 开始，这道题对应 `case=35`。

## 怎样复测

使用 [v1.0.0 的独立训练环境和数据](https://github.com/1nv1s1b1e/tang-poetry-rag/blob/v1.0.0/experiments/selector/README.md)。固定训练种子 20261229、训练集 768 题、验证集 96 题、合成测试集 192 题及同一批自然问法。两次运行的训练设置和划分摘要一致，均使用 L40S。下列命令在完成项目环境、语料和 Qwen3-0.6B 基座准备后，从项目根目录执行。选择未占用的输出路径。

```sh
python -m scripts.replay_selector --output runtime/published.json
python -m scripts.train_selector --train-seed 20261229 --output runtime/retrained-a
python -m scripts.replay_selector --adapter runtime/retrained-a/selector --output runtime/retrained.json
```

训练脚本固定了 Python、NumPy 和 PyTorch 的种子，未强制所有 GPU 算子使用确定性实现。这次能观察到数值差异，具体原因尚未隔离。一次额外复测不能估计波动范围，原来的三个种子实验仍按各自的记录报告。线上核对完整诗句时直接查询诗库，网页没有挂载这个四选一模型。

| 适配器 | SHA256 |
| --- | --- |
| 已发布 A 组 | `e2546a3e69e309c74e1c1a9cc3d861139b769dd1a751b7047e1ab4ad8756a8ee` |
| 复测时重新训练 | `0b6d4a66f76b45b9522865a92415d60a7af81e439ecd9a36fe67047f9244d4ed` |

[首次训练记录](https://github.com/1nv1s1b1e/tang-poetry-rag/blob/v1.0.0/evaluation/iteration8-lora-a.json) · [首次自然问法和换序结果](https://github.com/1nv1s1b1e/tang-poetry-rag/blob/v1.0.0/evaluation/iteration8-selector-checks.json) · [重新加载已发布权重](published-replay.json) · [同种子重训日志](retrained-a.json) · [重训后两批题的逐题预测](retrained-replay.json)
