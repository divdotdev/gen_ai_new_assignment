from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from load import read_pdf_documents
from split import create_text_chunks

load_dotenv()


def create_vector_index(
    chunks: list[Document],
    embedding_model: str = "models/embedding-001",
) -> InMemoryVectorStore:
    """Embed document chunks and store them in an in-memory vector store."""
    embeddings = GoogleGenerativeAIEmbeddings(model=embedding_model)
    return InMemoryVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
    )


if __name__ == "__main__":
    pages = read_pdf_documents()
    chunks = create_text_chunks(pages)
    index = create_vector_index(chunks)
    print(f"Vector index built with {len(chunks)} chunks.")
