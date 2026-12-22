"""Generate a clean multi-page sample PDF for testing the RAG chatbot pipeline.

Run:
    python sample_docs/generate_sample_pdf.py
"""

from __future__ import annotations

from pathlib import Path

from fpdf import FPDF

PAGES = [
    (
        "Page 1 - Introduction to Retrieval-Augmented Generation (RAG)",
        [
            "Retrieval-Augmented Generation (RAG) is an AI architecture that combines information "
            "retrieval from external knowledge sources with text generation from a Large Language "
            "Model (LLM). Instead of relying solely on facts memorized during training, a RAG "
            "system searches a curated document collection at query time and injects the most "
            "relevant excerpts directly into the model prompt.",
            "RAG solves three common limitations of standalone LLMs: hallucinated facts, stale "
            "training data, and lack of access to private documents such as internal manuals, "
            "research papers, contracts, or study notes. Because answers are grounded in retrieved "
            "passages, the assistant can cite exact filenames and page numbers for verification.",
            "A typical RAG system has two phases. The offline ingestion phase loads PDFs, splits "
            "pages into chunks, computes dense vector embeddings, and stores them in a vector "
            "database. The online query phase embeds the user question, retrieves the top matching "
            "chunks, and prompts the LLM to synthesize a cited answer.",
        ],
    ),
    (
        "Page 2 - Chunking Strategies and Token Overlap",
        [
            "Chunking splits long documents into smaller, semantically focused passages that fit "
            "comfortably within embedding and LLM context windows. Well-sized chunks typically "
            "range between 300 and 800 tokens. If chunks are too small, important context is lost. "
            "If chunks are too large, unrelated topics dilute the vector representation and lower "
            "retrieval precision.",
            "Natural-boundary chunking prioritizes paragraph breaks, line breaks, and sentence "
            "endings before falling back to hard token splits. Measuring chunk size in tokens with "
            "tiktoken (using the cl100k_base encoding) ensures alignment with OpenAI embedding "
            "models such as text-embedding-3-small.",
            "Chunk overlap copies a small trailing window (commonly 15% to 20% of the chunk size, "
            "such as 100 tokens for a 500-token chunk) from the end of one chunk into the start of "
            "the next chunk. Overlap prevents answers that span chunk boundaries from getting cut "
            "in half during retrieval.",
        ],
    ),
    (
        "Page 3 - Embeddings, ChromaDB, and Grounded Answers",
        [
            "Vector embeddings map text passages into high-dimensional numerical vectors where "
            "semantically similar sentences land close together in vector space. OpenAI's "
            "text-embedding-3-small model produces 1536-dimensional embeddings with strong retrieval "
            "accuracy at low cost. The exact same embedding model must be used for both document "
            "chunks and user questions.",
            "ChromaDB is a lightweight open-source vector database that runs locally via "
            "PersistentClient, saving vectors and metadata on disk inside a project directory. "
            "Using cosine distance (hnsw:space set to cosine), similarity scores can be computed "
            "as 1 minus distance, ranging from 0 (unrelated) to 1 (identical direction). Metadata "
            "fields such as source filename and page number enable filtered search and citations.",
            "Finally, the retrieval step returns the top-k matching chunks and formats them into "
            "a grounded system prompt. The LLM is instructed to answer strictly from the provided "
            "excerpts, cite [Source: filename, p. X], and decline to speculate when the PDFs do "
            "not contain enough information. This keeps responses trustworthy and auditable.",
        ],
    ),
]


def generate_sample_pdf(output_path: str | Path | None = None) -> Path:
    """Create `sample_rag_guide.pdf` and return its path."""
    target = (
        Path(output_path)
        if output_path is not None
        else Path(__file__).resolve().parent / "sample_rag_guide.pdf"
    )
    target.parent.mkdir(parents=True, exist_ok=True)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=18)

    for heading, paragraphs in PAGES:
        pdf.add_page()
        pdf.set_font("Helvetica", style="B", size=15)
        pdf.multi_cell(0, 9, heading)
        pdf.ln(4)
        pdf.set_font("Helvetica", size=11)
        for paragraph in paragraphs:
            pdf.multi_cell(0, 7, paragraph)
            pdf.ln(4)

    pdf.output(str(target))
    return target


if __name__ == "__main__":
    out = generate_sample_pdf()
    print(f"Generated sample PDF: {out}")
