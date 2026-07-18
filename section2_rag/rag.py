import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SECTION_DIR = Path(__file__).resolve().parent
VECTOR_STORE_DIR = SECTION_DIR / "vector_store"

# We will adjust this only if the test scores show it is necessary.
MIN_RELEVANCE_SCORE = 0.55
TOP_K = 3

NO_CONTEXT_MESSAGE = (
    "I could not find relevant information in the provided documents."
)

load_dotenv(PROJECT_ROOT / ".env.local", override=True)


def extract_text(response_content: object) -> str:
    """Extract plain text from a LangChain AI response."""

    if isinstance(response_content, str):
        return response_content.strip()

    if isinstance(response_content, list):
        text_parts: list[str] = []

        for block in response_content:
            if isinstance(block, str):
                text_parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")

                if isinstance(text, str):
                    text_parts.append(text)

        return "\n".join(text_parts).strip()

    return str(response_content).strip()


def load_vector_store(
    embeddings: GoogleGenerativeAIEmbeddings,
) -> FAISS:
    if not VECTOR_STORE_DIR.exists():
        raise RuntimeError(
            "Vector store not found. Run build_index.py first."
        )

    # Safe here because this index was generated locally by this project.
    return FAISS.load_local(
        folder_path=str(VECTOR_STORE_DIR),
        embeddings=embeddings,
        allow_dangerous_deserialization=True,
    )


def answer_question(question: str) -> str:
    if not question.strip():
        raise ValueError("The question cannot be empty.")

    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError(
            "GOOGLE_API_KEY is missing from .env.local"
        )

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )

    vector_store = load_vector_store(embeddings)

    retrieved = vector_store.similarity_search_with_relevance_scores(
        query=question,
        k=TOP_K,
    )

    print("\nRetrieval results:")

    for document, score in retrieved:
        source = document.metadata.get("source", "unknown")
        chunk_id = document.metadata.get("chunk_id", "unknown")

        print(
            f"- score={score:.3f} | "
            f"{source}#chunk-{chunk_id}"
        )

    relevant_documents = [
        (document, score)
        for document, score in retrieved
        if score >= MIN_RELEVANCE_SCORE
    ]

    if not relevant_documents:
        return NO_CONTEXT_MESSAGE

    context_blocks: list[str] = []
    citation_labels: list[str] = []

    for document, _score in relevant_documents:
        source = document.metadata.get("source", "unknown")
        chunk_id = document.metadata.get("chunk_id", "unknown")
        citation = f"{source}#chunk-{chunk_id}"

        citation_labels.append(citation)

        context_blocks.append(
            f"[{citation}]\n{document.page_content}"
        )

    context = "\n\n---\n\n".join(context_blocks)

    system_prompt = f"""
You are a careful question-answering assistant.

Answer only from the supplied QuickBite context.

Rules:
1. Do not use outside knowledge.
2. Do not invent missing information.
3. Add a citation after every factual claim using the exact format
   [filename#chunk-number].
4. Use only citation labels that appear in the supplied context.
5. If the context does not contain enough information, reply exactly:
   {NO_CONTEXT_MESSAGE}

Keep the answer concise and clear.
""".strip()

    human_prompt = f"""
Question:
{question}

Context:
{context}
""".strip()

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0,
        max_retries=2,
    )

    response = llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt),
        ]
    )

    answer = extract_text(response.content)

    # Extra safety: ensure the displayed answer contains source references.
    if answer != NO_CONTEXT_MESSAGE:
        has_citation = any(
            f"[{citation}]" in answer
            for citation in citation_labels
        )

        if not has_citation:
            formatted_sources = ", ".join(
                f"[{citation}]"
                for citation in citation_labels
            )
            answer += f"\n\nSources: {formatted_sources}"

    return answer


def main() -> None:
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
    else:
        question = input("Question: ").strip()

    try:
        answer = answer_question(question)
    except Exception as exc:
        print(f"\nError: {exc}")
        raise SystemExit(1) from exc

    print("\nAnswer:")
    print(answer)


if __name__ == "__main__":
    main()
