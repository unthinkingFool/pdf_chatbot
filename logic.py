import os
import logging
import tempfile
from typing import List, Tuple

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

# ── Logger ────────────────────────────────────────────────────────────────────
logger = logging.getLogger("pdf_chat")
logger.setLevel(logging.DEBUG)


# ── LLM initialisation ───────────────────────────────────────────────────────
def init_llm(model_name: str = "llama-3.3-70b-versatile") -> ChatGroq:
    """Initialise and return the Groq‑hosted LLM."""
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("GROQ_API_KEY not found in environment variables.")
    logger.info("Initialising LLM: %s", model_name)
    return ChatGroq(groq_api_key=groq_api_key, model_name=model_name)


# ── Prompt ────────────────────────────────────────────────────────────────────
PROMPT = ChatPromptTemplate.from_template("""\
You are a helpful assistant that answers questions based on the following context.
Please provide the most accurate answers based on the information given.
If the answer is not found in the context, say you don't know.

Context:
{context}

Question: {question}

Answer:

At first give a short answer based on the pdf, then give a detailed and most accurate answer.
""")


# ── PDF processing ────────────────────────────────────────────────────────────
def load_and_process_pdfs(
    pdf_paths: List[str],
    chunk_size: int = 1000,
    chunk_overlap: int = 50,
) -> Chroma:
    """
    Load one or more PDFs, split into chunks, embed, and store in ChromaDB.
    Returns the Chroma vectorstore.
    """
    all_docs = []
    for path in pdf_paths:
        logger.info("Loading PDF: %s", path)
        loader = PyPDFLoader(path)
        all_docs.extend(loader.load())

    logger.info("Total pages loaded: %d", len(all_docs))

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = text_splitter.split_documents(all_docs)
    logger.info("Total chunks created: %d", len(chunks))

    logger.info("Creating embeddings (sentence-transformers/all-MiniLM-L6-v2)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    logger.info("Storing chunks in ChromaDB...")
    vectorstore = Chroma.from_documents(chunks, embeddings)
    logger.info("Vectorstore ready with %d documents.", len(chunks))
    return vectorstore


# ── RAG chain ─────────────────────────────────────────────────────────────────
def _format_docs(docs):
    """Join document page_content with double newlines."""
    return "\n\n".join(doc.page_content for doc in docs)


def build_rag_chain(llm: ChatGroq, vectorstore: Chroma, k: int = 4):
    """Build and return the RAG chain + retriever."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    logger.info("Retriever ready (k=%d).", k)

    rag_chain = (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | PROMPT
        | llm
        | StrOutputParser()
    )
    return rag_chain, retriever


# ── Query helpers ─────────────────────────────────────────────────────────────
def query_rag(rag_chain, question: str) -> str:
    """Run the RAG chain and return the answer string."""
    logger.info("Querying RAG chain: %s", question)
    response = rag_chain.invoke(question)
    logger.info("Response received (%d chars).", len(response))
    return response


def get_sources(retriever, question: str) -> List[dict]:
    """Return source metadata for the retrieved documents."""
    logger.info("Retrieving sources for: %s", question)
    docs = retriever.invoke(question)
    sources = []
    for i, doc in enumerate(docs):
        sources.append(
            {
                "index": i + 1,
                "source": doc.metadata.get("source", "Unknown"),
                "page": doc.metadata.get("page", "N/A"),
                "snippet": doc.page_content[:300],
            }
        )
    return sources