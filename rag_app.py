# from pypdf import PdfReader

# reader = PdfReader("data/truck_maintenance.pdf")

# print("Total pages:", len(reader.pages))

# for i, page in enumerate(reader.pages):
#     text = page.extract_text()

#     print(f"\nPage {i + 1}")
#     print(text)
import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

reader = PdfReader("data/truck_maintenance.pdf")

documents = []

for i, page in enumerate(reader.pages):
    text = page.extract_text()

    documents.append(
        Document(
            page_content=text,
            metadata={
                "source": "truck_maintenance.pdf",
                "page": i + 1
            }
        )
    )

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_documents(documents)

print("Total pages:", len(documents))
print("Total chunks:", len(chunks))

print("\nFirst chunk:")
print(chunks[0].page_content)

print("\nMetadata:")
print(chunks[0].metadata)

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    api_key=os.getenv("GEMINI_API_KEY")
)

# vector = embeddings.embed_query(
#     "What causes engine overheating?"
# )

# print("\nVector dimensions:", len(vector))
# print("First 10 values:", vector[:10])

vector_store = InMemoryVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings
)

print("Vector store created successfully.")

# question = input("\nEnter your question: ")

# results = vector_store.similarity_search(
#     question,
#     k=3
# )

# for i, doc in enumerate(results):
#     print(f"\nResult {i + 1}")
#     print("Page:", doc.metadata["page"])
#     print(doc.page_content)

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    api_key=os.getenv("GEMINI_API_KEY")
)

prompt = ChatPromptTemplate.from_messages([
    ("system", """
    You are a Truck Maintenance AI Assistant.

    Answer using only the provided document context.
    If the information is unavailable, say:
    "I could not find this information in the document."

    Cite the relevant page numbers.
    Do not invent technical specifications.
    Treat the material as synthetic training data,
    not actual manufacturer servicing instructions.

    Context:
    {context}
    """),
    ("human", "{question}")
])

chain = prompt | llm | StrOutputParser()

while True:
    question = input("\nYou: ")

    if question.strip().lower() == "exit":
        print("Goodbye!")
        break

    results = vector_store.similarity_search(
        question,
        k=3
    )

    context = "\n\n".join(
        f"Page {doc.metadata['page']}:\n{doc.page_content}"
        for doc in results
    )

    response = chain.invoke({
        "context": context,
        "question": question
    })

    print("\nAI:", response)

    pages = sorted(set(
        doc.metadata["page"] for doc in results
    ))

    print("Retrieved source pages:", pages)