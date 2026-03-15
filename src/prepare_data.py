from datasets import load_dataset
from random import Random
import json
from pathlib import Path
from sklearn.model_selection import train_test_split


def dolly_to_instruction_format(example):
    """
    把 Dolly 的一条样本，转成统一的 instruction/input/output 格式。
    """
    instruction = example.get("instruction") or ""
    context = example.get("context") or ""
    response = example.get("response") or ""

    return {
        "instruction": instruction.strip(),
        "input": context.strip(),    # 这里简单把 context 放到 input 里
        "output": response.strip(),
    }


def save_jsonl(path: Path, data):
    """
    把若干条 dict 写成 JSONL 文件。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

# 想要的任务类别（Dolly 里的一部分）
SELECTED_CATEGORIES = [
    "closed_qa",
    "open_qa",
    "information_extraction",
]

TARGET_SIZE = 3000   # 最多保留这么多条，用来加快训练；以后可以调大

def main():
    print("==> 加载 Dolly 15k 数据集...")
    ds = load_dataset("databricks/databricks-dolly-15k")
    train_split = ds["train"]

    print(f"原始样本数: {len(train_split)}")

    # 1. 按 category 筛选
    print(f"按类别筛选: {SELECTED_CATEGORIES}")
    filtered = [
        ex for ex in train_split
        if ex.get("category") in SELECTED_CATEGORIES
    ]
    print(f"筛选后样本数: {len(filtered)}")

    # 2. 若样本太多，就随机抽一部分（TARGET_SIZE）
    if TARGET_SIZE is not None and len(filtered) > TARGET_SIZE:
        rnd = Random(42)
        rnd.shuffle(filtered)
        filtered = filtered[:TARGET_SIZE]
        print(f"抽样后样本数: {len(filtered)}")

    # 3. 转成统一的 instruction/input/output 格式
    print("==> 转换为 instruction/input/output 格式...")
    formatted = [dolly_to_instruction_format(ex) for ex in filtered]

    # 去掉 output 为空的样本
    formatted = [ex for ex in formatted if ex["output"]]
    print(f"去掉无输出样本后，剩余: {len(formatted)}")

    # 4. 划分 train/val/test
    print("==> 划分 train/val/test ...")
    train_data, temp = train_test_split(
        formatted, test_size=0.2, random_state=42
    )
    val_data, test_data = train_test_split(
        temp, test_size=0.5, random_state=42
    )
    print(f"train: {len(train_data)}, val: {len(val_data)}, test: {len(test_data)}")

    # 5. 保存为 JSONL
    project_root = Path(__file__).resolve().parents[1]
    processed_dir = project_root / "data" / "processed"

    print(f"==> 保存到 {processed_dir} ...")
    save_jsonl(processed_dir / "train.jsonl", train_data)
    save_jsonl(processed_dir / "val.jsonl", val_data)
    save_jsonl(processed_dir / "test.jsonl", test_data)

    print("完成！示例一条：")
    print(train_data[0])

if __name__ == "__main__":
    main()