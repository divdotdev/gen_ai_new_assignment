from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PDF_PATH = (
    BASE_DIR
    / "sample pdf"
    / "Comprehensive Guide to Common Illnesses & Symptom Reference.pdf"
)


def read_pdf_documents(file_path: str | Path = DEFAULT_PDF_PATH) -> list[Document]:
    """Extract text page by page from a PDF and return LangChain Documents."""
    pdf_path = Path(file_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    documents: list[Document] = []

    for page_num, page in enumerate(reader.pages, start=1):
        content = (page.extract_text() or "").strip()
        if content:
            documents.append(
                Document(
                    page_content=content,
                    metadata={"source": pdf_path.name, "page": page_num},
                )
            )

    return documents


if __name__ == "__main__":
    docs = read_pdf_documents()
    print(f"Loaded {len(docs)} pages from {DEFAULT_PDF_PATH.name}")
    if docs:
        print(docs[0].page_content[:300])
