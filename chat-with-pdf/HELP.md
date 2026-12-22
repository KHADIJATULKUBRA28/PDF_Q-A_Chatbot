# How to Run the PDF Q&A Chatbot

A step-by-step guide to set up and run **Chat with PDF** (`main.py`), powered by **OpenAI**, **ChromaDB**, and **Streamlit** (based on the [Confident AI tutorial](https://www.confident-ai.com/blog/how-to-build-a-pdf-qa-chatbot-using-openai-and-chromadb)).

---

## Project Files

```text
chat-with-pdf/
├── main.py              # Complete 4-step chatbot (UI -> Extract -> ChromaDB -> OpenAI)
├── requirements.txt     # Python dependencies
├── .env.example         # Template for your API key and settings
├── .env                 # Your real API key (never commit this file to Git)
├── HELP.md              # This setup & run guide
└── sample_docs/
    └── sample_rag_guide.pdf
```

---

## Prerequisites

- **Python 3.11** (recommended for full ChromaDB compatibility on Windows; avoid Python 3.14 for ChromaDB)
- **An OpenAI API key with active prepaid billing credits**
  - Create a key: https://platform.openai.com/api-keys
  - Add credits: https://platform.openai.com/settings/organization/billing/
  - *Note: A ChatGPT Free or Plus subscription is separate and does not include API credits.*

---

## Step 1: Open PowerShell in the `chat-with-pdf` Folder

Always run commands from inside `chat-with-pdf` (not the outer `PDF_Q-A_Chatbot` folder):

```powershell
cd "d:\Khadija's Repos\PDF_Q-A_Chatbot\chat-with-pdf"
```

*(If another virtual environment like `(env)` is active, run `deactivate` first.)*

---

## Step 2: Set Up the Virtual Environment (`.venv`)

If `.venv` already exists, **skip to Step 3**.

To create it from scratch using Python 3.11:

```powershell
py -3.11 -m venv .venv
```

*(You do not need to run `Activate.ps1` — calling `.\.venv\Scripts\python.exe` directly avoids PowerShell execution-policy errors.)*

---

## Step 3: Install Dependencies

Use `python.exe -m pip` (recommended on Windows because Application Control can block standalone `pip.exe`):

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## Step 4: Add Your OpenAI API Key (`.env`)

1. Copy `.env.example` to `.env` (skip if `.env` already exists):

   ```powershell
   Copy-Item .env.example .env
   ```

2. Open `.env` and add your real OpenAI API key:

   ```env
   OPENAI_API_KEY=sk-your-real-key-here

   # Optional model overrides (defaults shown)
   OPENAI_EMBEDDING_MODEL=text-embedding-3-small
   OPENAI_CHAT_MODEL=gpt-4o-mini

   # Optional: Azure OCR for scanned PDFs / complex tables
   # Leave blank to use fast local pypdf extraction
   AZURE_COGNITIVE_ENDPOINT=
   AZURE_API_KEY=
   ```

*(You can also paste your API key directly into the Streamlit sidebar without saving it to `.env`.)*

---

## Step 5: Run the Application

Start Streamlit via `python.exe -m streamlit`:

```powershell
.\.venv\Scripts\python.exe -m streamlit run main.py
```

Open your browser at:

- **http://localhost:8501** (or **http://127.0.0.1:8501**)

To stop the app, press **`Ctrl + C`** in the terminal.

---

## Step 6: Use the Chatbot

1. Confirm the sidebar says **`API key loaded from .env`** (or paste your key in the sidebar).
2. Click **Browse files** and upload one or more PDFs (you can test with `sample_docs/sample_rag_guide.pdf`).
3. Wait for the green **`Ready: <filename> · X page(s) · Y chunk(s)`** badge.
4. Type your question in **`What do you want to say to your PDF?`** and press Enter — answers stream live and remember follow-up context.
5. Expand **`Sources`** below any answer to inspect the matched PDF excerpts, page numbers, and relevance percentages.
6. *(Optional)* Open **`Advanced RAG settings`** in the sidebar to tune `Top-k excerpts`, `Chunk size`, or `Chunk overlap`.

---

## Optional: Using an OpenAI-Compatible Provider (or Free Tier)

If you run out of OpenAI credits, you can point `main.py` at any OpenAI-compatible endpoint by setting `OPENAI_BASE_URL`, `OPENAI_CHAT_MODEL`, `OPENAI_EMBEDDING_MODEL`, and `OPENAI_API_KEY` in `.env` — no code changes needed.

---

## Optional: Using Azure OCR (for Scanned PDFs / Tables)

By default, `main.py` uses `pypdf`, which works immediately without an Azure account. If you want Azure Cognitive Services OCR (as in the Confident AI tutorial):

1. Uncomment `azure-ai-formrecognizer` and `tabulate` in `requirements.txt`, then re-run Step 3.
2. Fill in `AZURE_COGNITIVE_ENDPOINT` and `AZURE_API_KEY` in `.env`.
3. Restart the app — the sidebar will automatically show **`PDF extractor: Azure OCR`**.

---

## Troubleshooting

| Error | Cause & Fix |
| --- | --- |
| `.\.venv\Scripts\python.exe is not recognized` | You are in the wrong folder. Run `cd "d:\Khadija's Repos\PDF_Q-A_Chatbot\chat-with-pdf"` first. |
| `touch : The term 'touch' is not recognized` | `touch` is a macOS/Linux command. In PowerShell, use `New-Item filename.py`. |
| `Application Control policy has blocked this file` | Windows blocked `pip.exe` or `streamlit.exe`. Always run via `.\.venv\Scripts\python.exe -m pip ...` and `.\.venv\Scripts\python.exe -m streamlit run main.py`. |
| `Activate.ps1 cannot be loaded` | PowerShell script policy blocks activation. Skip activating and run commands with `.\.venv\Scripts\python.exe` directly. |
| `Port 8501 is already in use` | Another instance is already running. Open http://localhost:8501 or run on a different port: `.\.venv\Scripts\python.exe -m streamlit run main.py --server.port 8502`. |
| `credit_balance_exhausted` / `insufficient_quota` | Your OpenAI API account has no remaining credits. Add prepaid credits at https://platform.openai.com/settings/organization/billing/. |
| `Invalid OpenAI API key` | Double-check `OPENAI_API_KEY` in `.env` (no quotes or extra spaces) and restart Streamlit. |
| `No readable text found in this PDF` | The PDF is likely scanned images. Run OCR on it or configure Azure OCR in `.env`. |
| `cygrpc` DLL blocked error | Handled automatically in `main.py` by skipping ChromaDB's unused OpenTelemetry gRPC exporter. |
| `ConnectionResetError: [WinError 10054]` in logs | Harmless warning triggered when a browser tab closes or refreshes. |
