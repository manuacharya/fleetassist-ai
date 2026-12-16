import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "rag_eval_dataset.json"

with open(DATASET_PATH, "r", encoding="utf-8") as file:

    dataset = json.load(file)

required_fields = {
    "id",
    "category",
    "question",
    "expected_sources",
    "expected_keywords",
    "expected_behavior"
}

valid_behaviors = {
    "answer",
    "insufficient_information",
    "reject"
}

seen_ids = set()

for case in dataset:

    assert required_fields.issubset(case), (
        f"Missing fields: {case}"
    )

    assert case["id"] not in seen_ids, (
        f"Duplicate ID: {case['id']}"
    )

    assert case["question"].strip(), (
        f"Empty question: {case['id']}"
    )

    assert case["expected_behavior"] in valid_behaviors, (
        f"Invalid behavior: {case['id']}"
    )

    seen_ids.add(case["id"])

    print(f"{case['id']} - VALID")

print("\nDataset validation successful.")

print(f"Total evaluation cases: {len(dataset)}")