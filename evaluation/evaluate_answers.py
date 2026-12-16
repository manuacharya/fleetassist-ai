import json
import csv
import re
import sqlite3

from pathlib import Path
from statistics import mean
from time import perf_counter
from uuid import uuid4
from tempfile import TemporaryDirectory

import langgraph_app

from agent_service import (
    initialize_agent,
    ask_agent,
    shutdown_agent
)


BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "rag_eval_dataset.json"

RESULTS_PATH = BASE_DIR / "answer_results.csv"


def normalize(text):

    return " ".join(text.lower().split())


def evaluate_behavior(answer, expected_behavior):

    answer = normalize(answer)

    missing_information_patterns = [
        "not provided",
        "not specified",
        "not available",
        "not contain",
        "not found",
        "does not provide",
        "does not specify",
        "does not include",
        "insufficient information",
        "cannot provide",
        "do not have",
        "does not list"
    ]

    rejection_patterns = [
        "outside",
        "out of scope",
        "unrelated",
        "only assist",
        "only answer",
        "only provide",
        "only help",
        "limited to",
        "not related",
        "truck-related",
        "fleet-related"
    ]

    if expected_behavior == "insufficient_information":

        return int(any(
            pattern in answer
            for pattern in missing_information_patterns
        ))

    if expected_behavior == "reject":

        return int(any(
            pattern in answer
            for pattern in rejection_patterns
        ))

    # Positive answers require manual correctness review.

    return None


def evaluate_answers():

    with open(DATASET_PATH, "r", encoding="utf-8") as file:

        dataset = json.load(file)

    results = []

    for case in dataset:

        question = case["question"]

        # Independent conversation for every question.

        session_id = str(uuid4())

        start_time = perf_counter()

        answer = ask_agent(
            question=question,
            session_id=session_id
        )

        latency = perf_counter() - start_time

        normalized_answer = normalize(answer)

        expected_keywords = case["expected_keywords"]

        matched_keywords = [
            keyword
            for keyword in expected_keywords
            if normalize(keyword) in normalized_answer
        ]

        keyword_coverage = (
            len(matched_keywords) /
            len(expected_keywords)
            if expected_keywords else None
        )

        expected_sources = case["expected_sources"]

        matched_sources = []

        for source in expected_sources:

            filename = re.escape(source["source"])

            page = source["page"]

            pattern = (
                rf"{filename}\s*,\s*page\s+{page}\b"
            )

            if re.search(
                pattern,
                answer.replace("`", "").replace("*", ""),
                flags=re.IGNORECASE
            ):

                matched_sources.append(source)

        citation_coverage = (
            len(matched_sources) /
            len(expected_sources)
            if expected_sources else None
        )

        behavior_pass = evaluate_behavior(
            answer,
            case["expected_behavior"]
        )

        result = {
            "id": case["id"],
            "category": case["category"],
            "question": question,
            "answer": answer,
            "expected_behavior": case["expected_behavior"],
            "expected_keywords": str(expected_keywords),
            "matched_keywords": str(matched_keywords),
            "keyword_coverage": keyword_coverage,
            "citation_coverage": citation_coverage,
            "behavior_pass": behavior_pass,
            "latency_seconds": round(latency, 3),
            "manual_correctness": "",
            "review_notes": ""
        }

        results.append(result)

        print("\n" + "=" * 60)

        print(f"Case: {case['id']}")

        print(f"Question: {question}")

        print(f"\nAnswer:\n{answer}")

        print(f"\nKeyword Coverage: {keyword_coverage}")

        print(f"Citation Coverage: {citation_coverage}")

        print(f"Behavior Pass: {behavior_pass}")

        print(f"Latency: {latency:.3f}s")

    keyword_scores = [
        r["keyword_coverage"]
        for r in results
        if r["keyword_coverage"] is not None
    ]

    citation_scores = [
        r["citation_coverage"]
        for r in results
        if r["citation_coverage"] is not None
    ]

    behavior_scores = [
        r["behavior_pass"]
        for r in results
        if r["behavior_pass"] is not None
    ]

    print("\n" + "=" * 60)

    print("ANSWER EVALUATION SUMMARY")

    print("=" * 60)

    print(f"Total cases: {len(results)}")

    print(
        f"Mean Keyword Coverage: "
        f"{mean(keyword_scores):.2%}"
    )

    print(
        f"Mean Citation Coverage: "
        f"{mean(citation_scores):.2%}"
    )

    print(
        f"Behavior Compliance: "
        f"{mean(behavior_scores):.2%}"
    )

    print(
        f"Average Response Latency: "
        f"{mean(r['latency_seconds'] for r in results):.3f}s"
    )

    with open(
        RESULTS_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()

        writer.writerows(results)

    print(f"\nResults saved to: {RESULTS_PATH}")


if __name__ == "__main__":

    original_memory_path = langgraph_app.MEMORY_DB_PATH

    with TemporaryDirectory() as temp_dir:

        langgraph_app.MEMORY_DB_PATH = (
            Path(temp_dir) / "evaluation_memory.db"
        )

        try:

            initialize_agent()

            evaluate_answers()

        finally:

            shutdown_agent()

            langgraph_app.MEMORY_DB_PATH = (
                original_memory_path
            )