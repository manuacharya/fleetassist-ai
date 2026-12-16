import os
from pathlib import Path
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"

documents = []

# Load all PDF documents
for pdf_file in sorted(DATA_DIR.glob("*.pdf")):

    print("Loading:", pdf_file.name)

    reader = PdfReader(pdf_file)

    for i, page in enumerate(reader.pages):

        text = page.extract_text()

        if text and text.strip():
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": pdf_file.name,
                        "page": i + 1
                    }
                )
            )

print("Total pages loaded:", len(documents))

if not documents:
    raise ValueError("No readable PDF documents found.")

# Split documents into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_documents(documents)

print("Total chunks:", len(chunks))

# Initialize embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    api_key=os.getenv("GEMINI_API_KEY")
)

# Initialize persistent vector database
vector_store = Chroma(
    collection_name="truck_maintenance",
    embedding_function=embeddings,
    persist_directory=str(CHROMA_DIR)
)

# Rebuild collection to prevent duplicate documents
vector_store.reset_collection()

# Generate and store embeddings
vector_store.add_documents(chunks)

print("Documents stored successfully.")
print("Vector database location:", CHROMA_DIR)
print("Stored chunks:", len(vector_store.get()["ids"]))