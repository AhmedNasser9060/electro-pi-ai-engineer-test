import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SECTION_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = SECTION_DIR / "documents"
VECTOR_STORE_DIR = SECTION_DIR / "vector_store"

load_dotenv(PROJECT_ROOT / ".env.local", override=True)


def load_documents() -> list[Document]:
    documents: list[Document] = []

    for file_path in sorted(DOCUMENTS_DIR.glob("*.md")):
        content = file_path.read_text(encoding="utf-8-sig").strip()

        if not content:
            print(f"Skipping empty file: {file_path.name}")
            continue

        documents.append(
            Document(
                page_content=content,
                metadata={"source": file_path.name},
            )
        )

    if not documents:
        raise RuntimeError(
            f"No Markdown documents found in {DOCUMENTS_DIR}"
        )

    return documents


def main() -> None:
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError(
            "GOOGLE_API_KEY is missing from .env.local"
        )

    documents = load_documents()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=450,
        chunk_overlap=80,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(documents)

    for chunk_number, chunk in enumerate(chunks, start=1):
        chunk.metadata["chunk_id"] = chunk_number

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings,
    )

    vector_store.save_local(str(VECTOR_STORE_DIR))

    print(f"Loaded documents: {len(documents)}")
    print(f"Created chunks: {len(chunks)}")
    print(f"Vector store saved to: {VECTOR_STORE_DIR}")

    print("\nChunks:")
    for chunk in chunks:
        source = chunk.metadata["source"]
        chunk_id = chunk.metadata["chunk_id"]
        preview = chunk.page_content.replace("\n", " ")[:80]
        print(f"- Chunk {chunk_id} | {source} | {preview}...")


if __name__ == "__main__":
    main()
