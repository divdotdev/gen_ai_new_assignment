from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from load import read_pdf_documents


def create_text_chunks(
    documents: list[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[Document]:
    """Split a list of Documents into smaller overlapping chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return text_splitter.split_documents(documents)


if __name__ == "__main__":
    raw_docs = read_pdf_documents()
    doc_chunks = create_text_chunks(raw_docs)
    print(f"Total chunks created: {len(doc_chunks)}")
    if doc_chunks:
        print("Sample chunk metadata:", doc_chunks[0].metadata)
        print("Sample chunk preview:", doc_chunks[0].page_content[:250])
