# 领域问答 QLoRA 微调

基于 Dolly 15k 的领域问答微调，零样本 vs 微调对比。

## 环境

Python 3.10+，CUDA。安装：`pip install -r requirements.txt`

## 流程

1. 数据准备：`python src/prepare_data.py`
2. 训练：`python src/train.py`
3. 评估：`python src/eval.py`

详见 STEPS_AND_FLOW.md。