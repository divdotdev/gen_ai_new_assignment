from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from embed import create_vector_index
from load import read_pdf_documents
from retrieve import get_relevant_context
from split import create_text_chunks

load_dotenv()


def answer_question(
    user_query: str,
    context: str,
    model_name: str = "gemini-2.5-flash",
) -> str:
    """Generate an answer to user_query grounded in the retrieved context."""
    model = ChatGoogleGenerativeAI(model=model_name)
    prompt = (
        "Use the following context to answer the question concisely and accurately.\n"
        "If the answer is not in the context, say you do not have enough information.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {user_query}"
    )
    response = model.invoke(prompt)
    return str(response.content)


def run_qa_session() -> None:
    """Build the vector index once and run an interactive Q&A loop."""
    documents = read_pdf_documents()
    chunks = create_text_chunks(documents)
    vector_index = create_vector_index(chunks)

    print("Document index ready. Type 'exit' or 'quit' to stop.")
    while True:
        user_query = input("\nQuestion: ").strip()
        if not user_query:
            continue
        if user_query.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        context = get_relevant_context(vector_index, user_query, top_k=3)
        reply = answer_question(user_query, context)
        print(f"\nAnswer:\n{reply}")


if __name__ == "__main__":
    run_qa_session()
