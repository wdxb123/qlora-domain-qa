from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from datasets import load_dataset
from peft import PeftModel
import json

FINETUNED_DIR = "outputs/qlora-dolly-final"  # 和 train.py 保存目录一致

# 和 train.py 里保持一致
MODEL_NAME = "Qwen/Qwen2-1.5B-Instruct"


def load_base_model_and_tokenizer():
    print(f"==> 加载 tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    # 处理 pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print("==> 配置 4-bit 量化 ...")
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )

    print(f"==> 加载 4-bit base 模型: {MODEL_NAME}")
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=quant_config,
        device_map="auto",
    )

    print("基础模型和 tokenizer 加载完成！")
    return base_model, tokenizer

def load_test_dataset():
    project_root = Path(__file__).resolve().parents[1]
    processed_dir = project_root / "data" / "processed"
    test_path = processed_dir / "test.jsonl"

    print(f"==> 从 {test_path} 加载 test 集 ...")
    raw_datasets = load_dataset("json", data_files={"test": str(test_path)})
    return raw_datasets["test"]

def build_prompt(example):
    instruction = example["instruction"]
    ctx = example.get("input") or ""

    if ctx:
        prompt = f"指令：{instruction}\n上下文：{ctx}\n回答："
    else:
        prompt = f"指令：{instruction}\n回答："

    return prompt

@torch.no_grad()
def generate_answer(model, tokenizer, prompt, max_new_tokens=256):
    model.eval()

    # 1. 把 prompt 变成张量
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # 2. 生成
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
    )

    # 3. 解码为文本
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # 4. 简单把 prompt 部分去掉，只留下模型新生成的回答
    if text.startswith(prompt):
        text = text[len(prompt):]

    return text.strip()

def main():
    # 1. 加载 base 模型和 tokenizer
    base_model, tokenizer = load_base_model_and_tokenizer()

    # 2. 加载微调后的 LoRA
    print(f"==> 从 {FINETUNED_DIR} 加载微调模型 ...")
    ft_model = PeftModel.from_pretrained(base_model, FINETUNED_DIR)
    ft_model.eval()

    # 3. 加载 test 数据
    test_ds = load_test_dataset()

    # 4. 对前 N 条样本做对比
    N = 50
    results = []
    for i, ex in enumerate(test_ds):
        if i >= N:
            break

        prompt = build_prompt(ex)
        gt = ex["output"]

        zero_answer = generate_answer(base_model, tokenizer, prompt)
        ft_answer = generate_answer(ft_model, tokenizer, prompt)

        results.append(
            {
                "instruction": ex["instruction"],
                "input": ex.get("input") or "",
                "ground_truth": gt,
                "zero_shot": zero_answer,
                "finetuned": ft_answer,
            }
        )

        print(f"样本 {i+1}/{N} 完成")

    # 5. 保存结果到文件
    project_root = Path(__file__).resolve().parents[1]
    out_path = project_root / "outputs" / "eval_compare.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"==> 已保存评估结果到 {out_path}")

if __name__ == "__main__":
    main()