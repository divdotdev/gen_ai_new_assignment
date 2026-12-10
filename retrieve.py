from langchain_core.vectorstores import VectorStore

from embed import create_vector_index
from load import read_pdf_documents
from split import create_text_chunks


def get_relevant_context(
    vector_store: VectorStore,
    query: str,
    top_k: int = 3,
) -> str:
    """Search the vector store and combine top matching chunks into a context string."""
    matched_docs = vector_store.similarity_search(query, k=top_k)
    sections = []
    for doc in matched_docs:
        page_label = doc.metadata.get("page", "?")
        sections.append(f"[Page {page_label}]\n{doc.page_content}")
    return "\n\n---\n\n".join(sections)


if __name__ == "__main__":
    chunks = create_text_chunks(read_pdf_documents())
    vector_index = create_vector_index(chunks)
    user_query = input("Enter your question: ")
    print(get_relevant_context(vector_index, user_query))
