"""Chat with PDF — clean, upgraded RAG chatbot following the Confident AI tutorial.

Tutorial:
    https://www.confident-ai.com/blog/how-to-build-a-pdf-qa-chatbot-using-openai-and-chromadb

Steps inside this file:
    1. Setup & Streamlit UI        (upload one or more PDFs, chat with streaming)
    2. Extract & clean PDF text    (pypdf by default; optional Azure OCR for scanned/table PDFs)
    3. Chunk & store in ChromaDB   (batched OpenAI embeddings with cosine similarity)
    4. Retrieve & stream answer    (top-k chunks reversed by relevance + chat history + citations)

Run:
    streamlit run main.py
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import sys
import types
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from openai import APIError, AuthenticationError, OpenAI, RateLimitError
from pypdf import PdfReader

# Load environment variables from chat-with-pdf/.env
load_dotenv(Path(__file__).resolve().parent / ".env", override=False)


# ---------------------------------------------------------------------------
# Helper: Import ChromaDB cleanly on Windows machines where grpcio's optional
# OpenTelemetry OTLP exporter (`cygrpc`) is blocked by Application Control.
# ---------------------------------------------------------------------------
def _import_chromadb():
    module_name = "opentelemetry.exporter.otlp.proto.grpc.trace_exporter"
    if module_name not in sys.modules:
        try:
            __import__(module_name)
        except ImportError:
            stub = types.ModuleType(module_name)

            class _DisabledOTLPSpanExporter:
                def __init__(self, *args, **kwargs):
                    raise RuntimeError("OTLP gRPC exporter is unavailable on this system.")

            stub.OTLPSpanExporter = _DisabledOTLPSpanExporter
            sys.modules[module_name] = stub

    import chromadb
    from chromadb.config import Settings as ChromaSettings
    from chromadb.utils import embedding_functions

    return chromadb, ChromaSettings, embedding_functions


chromadb, ChromaSettings, embedding_functions = _import_chromadb()

# Defaults (configurable via .env or the sidebar)
DEFAULT_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small").strip()
DEFAULT_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini").strip()
DEFAULT_BASE_URL = os.getenv("OPENAI_BASE_URL", "").strip() or None
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 5
EMBED_BATCH_SIZE = 64
MAX_HISTORY_MESSAGES = 6


@st.cache_resource
def get_chroma_client():
    """Create a single shared in-memory ChromaDB client (matching the tutorial)."""
    return chromadb.Client(ChromaSettings(anonymized_telemetry=False))


def _create_openai_client(api_key: str, base_url: str | None = None) -> OpenAI:
    return OpenAI(api_key=api_key, base_url=base_url or None)


def _format_openai_error(exc: Exception) -> str:
    """Turn OpenAI SDK exceptions into clear, actionable messages."""
    if isinstance(exc, AuthenticationError):
        return "Invalid API key. Check `OPENAI_API_KEY` in `chat-with-pdf/.env` or the sidebar."
    if isinstance(exc, RateLimitError):
        code = getattr(exc, "code", None)
        err_type = getattr(exc, "type", None)
        if code in {"insufficient_quota", "credit_balance_exhausted"} or err_type == "insufficient_quota":
            return (
                "OpenAI API has no credits remaining (`credit_balance_exhausted`). "
                "Add credits at https://platform.openai.com/settings/organization/billing/ "
                "(ChatGPT Free/Plus does not include API credits)."
            )
        return "API rate limit reached. Wait a moment and try again."
    if isinstance(exc, APIError):
        return f"API error: {exc}"
    return str(exc)


# ---------------------------------------------------------------------------
# STEP 2: Extract & clean text from uploaded PDF(s)
# ---------------------------------------------------------------------------
def _clean_text(text: str) -> str:
    """Remove extraction noise while preserving paragraph breaks."""
    if not text:
        return ""
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    # Rejoin words hyphenated across line breaks (e.g., "embed-\ndings" -> "embeddings")
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def extract_pdf_content(
    pdf_bytes: bytes,
    source_name: str,
    azure_endpoint: str = "",
    azure_key: str = "",
) -> list[dict]:
    """Extract page text (and tables when Azure OCR is configured).

    Returns records shaped like:
        {"content": str, "source": str, "page_number": str, "type": "raw_content" | "table_content"}
    """
    # Optional path: Azure Cognitive Services OCR (exact tutorial method for scanned PDFs/tables)
    if azure_endpoint and azure_key:
        from azure.ai.formrecognizer import DocumentAnalysisClient
        from azure.core.credentials import AzureKeyCredential
        from tabulate import tabulate

        ocr_client = DocumentAnalysisClient(azure_endpoint, AzureKeyCredential(azure_key))
        poller = ocr_client.begin_analyze_document("prebuilt-document", document=pdf_bytes)
        doc_info = poller.result().to_dict()

        results = []
        for page in doc_info["pages"]:
            page_content = _clean_text(" ".join(line["content"] for line in page["lines"]))
            if page_content:
                results.append(
                    {
                        "content": page_content,
                        "source": source_name,
                        "page_number": str(page["page_number"]),
                        "type": "raw_content",
                    }
                )

        for table in doc_info.get("tables", []):
            col_headers = [
                cell["content"]
                for cell in table["cells"]
                if cell["kind"] == "columnHeader" and cell["column_span"] == 1
            ]
            data_rows = [[] for _ in range(table["row_count"])]
            for cell in table["cells"]:
                if cell["kind"] == "content":
                    for _ in range(cell["column_span"]):
                        data_rows[cell["row_index"]].append(cell["content"])
            data_rows = [row for row in data_rows if row]
            markdown_table = tabulate(data_rows, headers=col_headers, tablefmt="pipe")
            results.append(
                {
                    "content": markdown_table,
                    "source": source_name,
                    "page_number": str(table["bounding_regions"][0]["page_number"]),
                    "type": "table_content",
                }
            )
        return results

    # Default path: fast local PDF extraction with pypdf (no Azure account needed)
    reader = PdfReader(io.BytesIO(pdf_bytes))
    results = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = _clean_text(page.extract_text() or "")
        if text:
            results.append(
                {
                    "content": text,
                    "source": source_name,
                    "page_number": str(page_num),
                    "type": "raw_content",
                }
            )
    return results


def chunk_records(
    records: list[dict],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict]:
    """Split long page texts into overlapping chunks while keeping tables intact."""
    chunks = []
    for rec in records:
        content = rec["content"].strip()
        if not content:
            continue
        if rec["type"] == "table_content" or len(content) <= chunk_size:
            chunks.append(rec)
            continue

        start = 0
        while start < len(content):
            end = start + chunk_size
            piece = content[start:end]
            # Prefer splitting on paragraph, sentence, or word boundaries
            if end < len(content):
                split_at = max(piece.rfind("\n\n"), piece.rfind(". "), piece.rfind(" "))
                if split_at > chunk_size // 2:
                    end = start + split_at + 1
                    piece = content[start:end]
            piece = piece.strip()
            if piece:
                chunks.append(
                    {
                        "content": piece,
                        "source": rec["source"],
                        "page_number": rec["page_number"],
                        "type": rec["type"],
                    }
                )
            if end >= len(content):
                break
            start = max(start + 1, end - overlap)
    return chunks


# ---------------------------------------------------------------------------
# STEP 3: Store extracted PDF chunks in ChromaDB using OpenAI embeddings
# ---------------------------------------------------------------------------
def store_in_chromadb(
    client,
    collection_name: str,
    chunks: list[dict],
    api_key: str,
    embedding_model: str,
    base_url: str | None = None,
):
    """Recreate the session's collection and store chunks in batches using cosine similarity."""
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    ef_kwargs = {"api_key": api_key, "model_name": embedding_model}
    if base_url:
        ef_kwargs["api_base"] = base_url
    openai_ef = embedding_functions.OpenAIEmbeddingFunction(**ef_kwargs)

    collection = client.create_collection(
        name=collection_name,
        embedding_function=openai_ef,
        metadata={"hnsw:space": "cosine"},
    )

    # Batch inserts so large PDFs never exceed OpenAI's per-request token limit
    for start in range(0, len(chunks), EMBED_BATCH_SIZE):
        batch = chunks[start : start + EMBED_BATCH_SIZE]
        collection.add(
            documents=[c["content"] for c in batch],
            metadatas=[
                {"source": c["source"], "page_number": c["page_number"], "type": c["type"]}
                for c in batch
            ],
            ids=[str(i) for i in range(start + 1, start + len(batch) + 1)],
        )
    return collection


# ---------------------------------------------------------------------------
# STEP 4: Retrieve top-k chunks from ChromaDB and stream an OpenAI answer
# ---------------------------------------------------------------------------
def retrieve_context(collection, question: str, n_results: int = DEFAULT_TOP_K):
    """Query ChromaDB and return formatted reversed context + display sources."""
    total = collection.count()
    if total == 0:
        return "", []

    q = collection.query(
        query_texts=[question],
        n_results=max(1, min(n_results, total)),
        include=["documents", "metadatas", "distances"],
    )
    docs = q["documents"][0]
    metas = q["metadatas"][0]
    distances = q["distances"][0]

    # Reverse order (matching the tutorial): ChromaDB returns best match first,
    # so placing it last puts the strongest context closest to the question.
    paired = list(zip(docs, metas, distances))
    paired_reversed = list(reversed(paired))

    context_blocks = [
        f"[Source: {meta.get('source', 'PDF')} | Page {meta.get('page_number', '?')} "
        f"| {meta.get('type', 'raw_content')}]\n{doc}"
        for doc, meta, _ in paired_reversed
    ]
    context = "\n\n---\n\n".join(context_blocks)

    # Display sources best-match first with cosine similarity percentage
    sources = [
        {
            "source": meta.get("source", "PDF"),
            "page": meta.get("page_number", "?"),
            "type": meta.get("type", "raw_content"),
            "score": round(max(0.0, min(1.0, 1.0 - float(dist))) * 100),
            "text": doc,
        }
        for doc, meta, dist in paired
    ]
    return context, sources


def build_chat_messages(
    question: str,
    context: str,
    chat_history: list[dict] | None = None,
) -> list[dict]:
    """Assemble system rules, recent conversation turns, and retrieved PDF context."""
    messages = [
        {
            "role": "system",
            "content": (
                "You answer questions solely based on the provided PDF excerpts. "
                "Use a clear, concise, unbiased tone. Cite sources inline like `(filename, p. 2)`. "
                "If the answer is not in the excerpts, say you cannot find the answer in the uploaded PDFs."
            ),
        }
    ]

    if chat_history:
        for msg in chat_history[-MAX_HISTORY_MESSAGES:]:
            if msg.get("role") in {"user", "assistant"} and msg.get("content"):
                messages.append({"role": msg["role"], "content": msg["content"]})

    messages.append(
        {
            "role": "user",
            "content": f"PDF excerpts:\n\n{context}\n\nQuestion: {question}",
        }
    )
    return messages


def stream_answer(
    question: str,
    context: str,
    api_key: str,
    chat_model: str,
    chat_history: list[dict] | None = None,
    base_url: str | None = None,
):
    """Yield response text chunks from OpenAI Chat Completions with streaming enabled."""
    openai_client = _create_openai_client(api_key, base_url=base_url)
    messages = build_chat_messages(question, context, chat_history)

    stream = openai_client.chat.completions.create(
        model=chat_model,
        temperature=0,
        messages=messages,
        stream=True,
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def _render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)} excerpts)"):
        for i, src in enumerate(sources, start=1):
            st.markdown(
                f"**{i}. `{src['source']}` · Page {src['page']}** "
                f"— Relevance: `{src['score']}%`"
            )
            st.caption(src["text"])


# ---------------------------------------------------------------------------
# STEP 1: Build the clean Streamlit Chatbot UI
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Chat with PDF", page_icon="📄", layout="centered")

    st.markdown(
        """
        <style>
        .block-container { padding-top: 2rem; max-width: 800px; }
        .doc-badge {
            display: inline-block;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(16, 185, 129, 0.35);
            font-size: 0.85rem;
            margin-bottom: 0.75rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Session-scoped state & isolated ChromaDB collection name
    defaults = {
        "session_id": uuid.uuid4().hex[:8],
        "messages": [],
        "index_key": None,
        "indexed_files": [],
        "chunk_count": 0,
        "page_count": 0,
        "collection": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    env_key = os.getenv("OPENAI_API_KEY", "").strip()
    azure_endpoint = os.getenv("AZURE_COGNITIVE_ENDPOINT", "").strip()
    azure_key = os.getenv("AZURE_API_KEY", "").strip()

    # Minimal sidebar
    with st.sidebar:
        st.subheader("Settings")
        if env_key and not env_key.startswith("sk-your-"):
            st.success("API key loaded from `.env`")
            api_key = env_key
        else:
            api_key = st.text_input("OpenAI API Key", type="password", placeholder="sk-...")

        chat_model = st.selectbox(
            "Chat model",
            ["gpt-4o-mini", "gpt-4o"],
            index=0 if DEFAULT_CHAT_MODEL != "gpt-4o" else 1,
        )
        embedding_model = st.selectbox(
            "Embedding model",
            ["text-embedding-3-small", "text-embedding-3-large"],
            index=0 if DEFAULT_EMBEDDING_MODEL != "text-embedding-3-large" else 1,
        )

        with st.expander("Advanced RAG settings"):
            top_k = st.slider("Top-k excerpts", min_value=1, max_value=10, value=DEFAULT_TOP_K)
            chunk_size = st.slider("Chunk size (chars)", min_value=400, max_value=2000, value=DEFAULT_CHUNK_SIZE, step=100)
            chunk_overlap = st.slider("Chunk overlap (chars)", min_value=0, max_value=min(400, chunk_size // 2), value=min(DEFAULT_CHUNK_OVERLAP, chunk_size // 2), step=50)

        st.divider()
        ocr_label = "Azure OCR" if (azure_endpoint and azure_key) else "pypdf (local)"
        st.caption(f"PDF extractor: **{ocr_label}**")
        st.caption("Vector DB: **ChromaDB (cosine)**")
        if DEFAULT_BASE_URL:
            st.caption(f"Endpoint: `{DEFAULT_BASE_URL}`")

        if st.session_state.messages and st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # Header
    st.title("📄 Chat with PDF")
    st.caption("Upload one or more PDFs and ask questions — powered by OpenAI and ChromaDB.")

    # Multi-PDF uploader
    uploaded_files = st.file_uploader(
        "Choose PDF file(s)",
        type="pdf",
        accept_multiple_files=True,
    )

    if not uploaded_files:
        # Clean up stale state when user removes uploaded PDF(s)
        if st.session_state.collection is not None:
            st.session_state.collection = None
            st.session_state.index_key = None
            st.session_state.indexed_files = []
            st.session_state.chunk_count = 0
            st.session_state.page_count = 0
            st.session_state.messages = []
    else:
        # Track file contents + embedding settings so changing any of them re-indexes cleanly
        hasher = hashlib.sha256()
        file_payloads = []
        for uf in uploaded_files:
            data = uf.getvalue()
            hasher.update(uf.name.encode("utf-8"))
            hasher.update(data)
            file_payloads.append((uf.name, data))

        current_key = (hasher.hexdigest(), embedding_model, chunk_size, chunk_overlap)
        if current_key != st.session_state.index_key:
            if not api_key or api_key.startswith("sk-your-"):
                st.warning("Add your `OPENAI_API_KEY` in `.env` or the sidebar to index PDFs.")
            else:
                names = ", ".join(name for name, _ in file_payloads)
                with st.spinner(f"Reading and indexing **{names}**..."):
                    try:
                        all_records = []
                        for name, data in file_payloads:
                            all_records.extend(
                                extract_pdf_content(data, name, azure_endpoint, azure_key)
                            )

                        if not all_records:
                            st.error(
                                "No readable text found in the uploaded PDF(s). "
                                "For scanned PDFs, configure Azure OCR in `.env`."
                            )
                        else:
                            chunks = chunk_records(all_records, chunk_size=chunk_size, overlap=chunk_overlap)
                            chroma_client = get_chroma_client()
                            col_name = f"pdf_{st.session_state.session_id}"
                            collection = store_in_chromadb(
                                chroma_client,
                                col_name,
                                chunks,
                                api_key,
                                embedding_model,
                                base_url=DEFAULT_BASE_URL,
                            )

                            st.session_state.collection = collection
                            st.session_state.index_key = current_key
                            st.session_state.indexed_files = [name for name, _ in file_payloads]
                            st.session_state.page_count = len(
                                {(r["source"], r["page_number"]) for r in all_records}
                            )
                            st.session_state.chunk_count = len(chunks)
                            st.session_state.messages = []
                    except Exception as exc:
                        st.error(_format_openai_error(exc))

    # Indexed status badge
    if st.session_state.collection is not None and st.session_state.indexed_files:
        label = ", ".join(st.session_state.indexed_files)
        st.markdown(
            f'<div class="doc-badge">Ready: <strong>{label}</strong> '
            f'&middot; {st.session_state.page_count} page(s) '
            f'&middot; {st.session_state.chunk_count} chunk(s)</div>',
            unsafe_allow_html=True,
        )

    st.divider()

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                _render_sources(message["sources"])

    # Chat input
    if prompt := st.chat_input("What do you want to say to your PDF?"):
        if st.session_state.collection is None:
            st.warning("Please upload and index at least one PDF first.")
            return
        if not api_key or api_key.startswith("sk-your-"):
            st.warning("Please enter your OpenAI API key in `.env` or the sidebar.")
            return

        history_before_turn = list(st.session_state.messages)

        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching PDF..."):
                    context, sources = retrieve_context(
                        st.session_state.collection,
                        prompt,
                        n_results=top_k,
                    )
                reply = st.write_stream(
                    stream_answer(
                        prompt,
                        context,
                        api_key,
                        chat_model,
                        chat_history=history_before_turn,
                        base_url=DEFAULT_BASE_URL,
                    )
                )
            except Exception as exc:
                st.error(_format_openai_error(exc))
                return

            _render_sources(sources)

        st.session_state.messages.append(
            {"role": "assistant", "content": reply, "sources": sources}
        )


if __name__ == "__main__":
    main()
