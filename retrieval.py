import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from time import perf_counter
from logging_config import logger

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "chroma_db"

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    api_key=os.getenv("GEMINI_API_KEY")
)

vector_store = Chroma(
    collection_name="truck_maintenance",
    embedding_function=embeddings,
    persist_directory=str(CHROMA_DIR)
)

def retrieve_documents(
    question: str,
    k: int = 3,
    threshold: float = 0.75
):

    start_time = perf_counter()

    logger.info(
        "Retrieval started | top_k=%s | threshold=%s",
        k,
        threshold
    )

    try:

        results = vector_store.similarity_search_with_score(
            question,
            k=k
        )

        filtered_results = [
            (doc, score)
            for doc, score in results
            if score <= threshold
        ]

        latency = perf_counter() - start_time

        logger.info(
            "Retrieval completed | candidates=%s | "
            "accepted=%s | latency=%.3fs",
            len(results),
            len(filtered_results),
            latency
        )

        return filtered_results

    except Exception:

        logger.exception("Retrieval failed")

        raise


if __name__ == "__main__":

    print("Stored chunks:", len(vector_store.get()["ids"]))

    question = input("\nEnter your question: ")

    results = retrieve_documents(question)

    if not results:
        print("No sufficiently relevant documents found.")

    else:
        print("Relevant chunks:", len(results))

        for i, (doc, score) in enumerate(results, start=1):

            print(f"\n--- Result {i} ---")
            print("Source:", doc.metadata["source"])
            print("Page:", doc.metadata["page"])
            print("Distance score:", round(score, 4))
            print("Content:", doc.page_content)