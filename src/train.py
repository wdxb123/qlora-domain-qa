from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from pathlib import Path
import torch


# 先选一个模型名字（后面可以改）
MODEL_NAME = "Qwen/Qwen2-1.5B-Instruct"  # 示例，你也可以用别的 HF 模型名


def load_4bit_model_and_tokenizer():
    print(f"==> 加载 tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    # 有些模型没有 pad_token，这里统一处理一下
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

    print(f"==> 加载 4-bit 模型: {MODEL_NAME}")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=quant_config,
        device_map="auto",
    )

    print("模型与 tokenizer 加载完成！")
    return model, tokenizer

def add_lora_to_model(model):
    print("==> 配置 LoRA ...")
    lora_config = LoraConfig(
        r=32,
        lora_alpha=64,  # 一般 2 * r
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model

def build_prompt(example):
    """
    把一条 {instruction, input, output} 转成纯文本 prompt。
    这里用一个简单的格式，你之后可以根据模型改成 chat 模板。
    """
    instruction = example["instruction"]
    ctx = example.get("input") or ""
    answer = example["output"]

    if ctx:
        prompt = f"指令：{instruction}\n上下文：{ctx}\n回答：{answer}"
    else:
        prompt = f"指令：{instruction}\n回答：{answer}"

    return prompt

def load_tokenized_datasets(tokenizer):
    project_root = Path(__file__).resolve().parents[1]
    processed_dir = project_root / "data" / "processed"

    data_files = {
        "train": processed_dir / "train.jsonl",
        "validation": processed_dir / "val.jsonl",
    }

    print(f"==> 从 {processed_dir} 加载数据集 ...")
    raw_datasets = load_dataset("json", data_files={k: str(v) for k, v in data_files.items()})

    max_length = 512  # 后面显存不够可以调小

    def tokenize_fn(example):
        # 把 instruction/input/output 拼成一个完整 prompt
        text = build_prompt(example)
        tokens = tokenizer(
            text,
            max_length=max_length,
            truncation=True,
            padding="max_length",
        )
        # labels 和 input_ids 一样（自回归语言模型）
        tokens["labels"] = tokens["input_ids"].copy()
        return tokens

    print("==> 对 train/validation 做 tokenization ...")
    tokenized_train = raw_datasets["train"].map(
        tokenize_fn,
        batched=False,
        remove_columns=raw_datasets["train"].column_names,
    )
    tokenized_val = raw_datasets["validation"].map(
        tokenize_fn,
        batched=False,
        remove_columns=raw_datasets["validation"].column_names,
    )

    return tokenized_train, tokenized_val

def create_trainer(model, tokenizer, train_dataset, val_dataset):
    output_dir = "outputs/qlora-dolly"

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=2,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        bf16=torch.cuda.is_available(),  # 有 GPU 就用 bf16，没有可以改成 fp16=False
        fp16=False,
        report_to=[],  # 暂时不接 W&B
    )

    # 简单的语言模型 collator：不额外处理，已经有 labels 了
    from transformers import DataCollatorForLanguageModeling
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    return trainer
    
def main():
    model, tokenizer = load_4bit_model_and_tokenizer()
    model = add_lora_to_model(model)

    # 加载 tokenized 数据
    train_dataset, val_dataset = load_tokenized_datasets(tokenizer)
    print("样本示例：", train_dataset[0])

    # 创建 Trainer 并开始训练
    trainer = create_trainer(model, tokenizer, train_dataset, val_dataset)
    trainer.train()

    # 训练结束后保存 LoRA 适配器
    save_dir = "outputs/qlora-dolly-final"
    print(f"==> 保存微调后的 LoRA 到 {save_dir}")
    trainer.model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)


if __name__ == "__main__":
    main()