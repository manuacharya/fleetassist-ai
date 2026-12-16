import json
import csv
from pathlib import Path
from statistics import mean
from time import perf_counter

from retrieval import retrieve_documents


BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "rag_eval_dataset.json"

RESULTS_PATH = BASE_DIR / "retrieval_results.csv"

TOP_K = 3

THRESHOLD = 0.75


def evaluate_retrieval():

    with open(DATASET_PATH, "r", encoding="utf-8") as file:

        dataset = json.load(file)

    results = []

    for case in dataset:

        question = case["question"]

        expected_sources = {
            (item["source"], item["page"])
            for item in case["expected_sources"]
        }

        start_time = perf_counter()

        retrieved = retrieve_documents(
            question,
            k=TOP_K,
            threshold=THRESHOLD
        )

        latency = perf_counter() - start_time

        retrieved_sources = []

        for document, score in retrieved:

            source = (
                document.metadata["source"],
                document.metadata["page"]
            )

            if source not in retrieved_sources:

                retrieved_sources.append(source)

        retrieved_set = set(retrieved_sources)

        relevant_sources = (
            expected_sources & retrieved_set
        )

        hit = None
        precision = None
        recall = None
        reciprocal_rank = None
        rejection_pass = None

        if expected_sources:

            hit = int(bool(relevant_sources))

            precision = (
                len(relevant_sources) /
                len(retrieved_sources)
                if retrieved_sources else 0.0
            )

            recall = (
                len(relevant_sources) /
                len(expected_sources)
            )

            reciprocal_rank = 0.0

            for rank, source in enumerate(
                retrieved_sources, start=1
            ):

                if source in expected_sources:

                    reciprocal_rank = 1 / rank

                    break

        elif case["expected_behavior"] == "reject":

            rejection_pass = int(
                len(retrieved_sources) == 0
            )

        result = {
            "id": case["id"],
            "category": case["category"],
            "question": question,
            "expected_sources": str(
                sorted(expected_sources)
            ),
            "retrieved_sources": str(retrieved_sources),
            "retrieved_chunks": len(retrieved),
            "hit": hit,
            "precision": precision,
            "recall": recall,
            "reciprocal_rank": reciprocal_rank,
            "rejection_pass": rejection_pass,
            "latency_seconds": round(latency, 3)
        }

        results.append(result)

        print("\n" + "=" * 60)

        print(f"Case: {case['id']}")

        print(f"Question: {question}")

        print(f"Expected: {expected_sources}")

        print(f"Retrieved: {retrieved_sources}")

        print(f"Hit: {hit}")

        print(f"Precision: {precision}")

        print(f"Recall: {recall}")

        print(f"Reciprocal Rank: {reciprocal_rank}")

        print(f"Rejection Pass: {rejection_pass}")

        print(f"Latency: {latency:.3f} seconds")

    # Calculate overall metrics

    scored = [
        result for result in results
        if result["hit"] is not None
    ]

    rejection_cases = [
        result for result in results
        if result["rejection_pass"] is not None
    ]

    print("\n" + "=" * 60)

    print("RETRIEVAL EVALUATION SUMMARY")

    print("=" * 60)

    print(f"Total cases: {len(results)}")

    print(f"Source-scored cases: {len(scored)}")

    print(
        f"Hit Rate: "
        f"{mean(r['hit'] for r in scored):.2%}"
    )

    print(
        f"Mean Precision: "
        f"{mean(r['precision'] for r in scored):.2%}"
    )

    print(
        f"Mean Recall: "
        f"{mean(r['recall'] for r in scored):.2%}"
    )

    print(
        f"MRR: "
        f"{mean(r['reciprocal_rank'] for r in scored):.4f}"
    )

    print(
        f"Out-of-scope Rejection Rate: "
        f"{mean(r['rejection_pass'] for r in rejection_cases):.2%}"
    )

    print(
        f"Average Latency: "
        f"{mean(r['latency_seconds'] for r in results):.3f}s"
    )

    # Export results to CSV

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

    evaluate_retrieval()