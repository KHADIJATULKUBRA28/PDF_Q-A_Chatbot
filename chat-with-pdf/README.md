# Chat with PDF (OpenAI + ChromaDB)

A clean, upgraded single-file Streamlit RAG chatbot based on the [Confident AI tutorial](https://www.confident-ai.com/blog/how-to-build-a-pdf-qa-chatbot-using-openai-and-chromadb).

## Highlights

- **Single readable file (`main.py`)** organized into clear Steps 1–4
- **Multi-PDF upload** with text cleanup (hyphenation & whitespace fixes) and optional **Azure OCR + table extraction**
- **Batched ChromaDB embeddings** with cosine similarity and session-isolated collections
- **Streaming answers** with follow-up conversation memory and ranked source citations (`%` relevance + page numbers)
- **Optional `OPENAI_BASE_URL`** in `.env` to work with OpenAI-compatible endpoints without code changes

## Quick Start

See [`HELP.md`](HELP.md) for full setup and troubleshooting, or run:

```powershell
cd "d:\Khadija's Repos\PDF_Q-A_Chatbot\chat-with-pdf"
.\.venv\Scripts\python.exe -m streamlit run main.py
```
