# ConsentRAG
Consent-aware PDF intelligence using LangGraph, persistent Chroma, structured LLM grading and Tavily. The assistant searches the web only after explicit permission.

## Setup (Windows PowerShell, VS Code)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -c "from langgraph.graph import StateGraph; import chromadb; print('Imports OK')"
.\.venv\Scripts\python.exe -m ipykernel install --user --name consentrag --display-name ConsentRAG
```
Fill `.env` with Google and Tavily API keys. Open `rag_agent.ipynb`, select ConsentRAG kernel, run cells in order. Change model identifiers in the configuration cell if your provider does not offer the reference models. No keys are required for mocked routing tests. Windows Code Integrity may block native extensions; consult your administrator for approved packages or use an authorized environment. Do not disable security controls.

## Streamlit demo
From the project directory, after setup:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502
```

Open http://127.0.0.1:8502, upload a PDF and check the extracted text preview. The first question indexes the extracted pages with Google embeddings. Set `GOOGLE_API_KEY` for questions and `TAVILY_API_KEY` for optional web searches. When the PDF lacks evidence, choose whether to search the web for that question.

Switching or removing the upload clears the current chat and pending permission. The app deletes the temporary PDF after reading it. The project keeps extracted chunks and embeddings in `chroma_db` for reuse across local sessions.

## Scanned PDFs
OCR runs locally on image pages with no embedded text. Text pages use pypdf. For scanned files, install the English and Arabic Tesseract models once in the project environment:

```powershell
$tessdata = ".venv\share\tessdata"
New-Item -ItemType Directory -Force -Path $tessdata
foreach ($lang in "eng", "ara") {
    Invoke-WebRequest "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/$lang.traineddata" -OutFile "$tessdata\$lang.traineddata"
}
```

PyMuPDF includes the OCR engine. If you already have language files, set `TESSDATA_PREFIX` to their directory. Choose `ocr_language="eng+ara"` (default), `"eng"`, `"ara"`, or `None` to disable OCR in the notebook configuration. Rerun from configuration after changing the PDF or language.

## Workflow
```mermaid
flowchart TD
 S([START]) --> R[retrieve] --> G[grade_documents] --> D{Evidence sufficient?}
 D -->|yes| P[generate_pdf_answer] --> E([END])
 D -->|no| A[ask_user: interrupt] --> C{Explicit approval?}
 C -->|yes| W[web_search] --> B[generate_web_answer] --> E
 C -->|no| N[no_answer] --> E
```
The PDF is indexed once per content/settings fingerprint. Page numbers are one-based. Each question uses a new thread ID; resume uses the same ID. Source identifiers are resolved against actual retrieved evidence, not invented URLs.

## Tests
Run `python -m pytest -q`. Routing tests use injected mock services, not real LLM grading. For live checks run notebook examples: T1 `What is the default top-k?` (page 2); T2 `Who created LangGraph?` (yes); T3 same question (no); T4 same-topic missing detail `What year was LangGraph first released?` (expect interrupt); T5 missing file path. Blank PDF is an additional test. Check that T1/T3 make no search calls and that T2 searches only after resume.

## Requirements coverage
| Requirement | Implementation |
|---|---|
| FR1 | load_pdf, page metadata |
| FR2 | make_chunks, make_retriever, persistent Chroma |
| FR3 | configurable top_k=4 |
| FR4 | Grade schema, strict evidence prompt |
| FR5 | generate_pdf_answer, evidence ID mapping |
| FR6 | ask_user, interrupt, InMemorySaver |
| FR7 | web_search, generate_web_answer |
| FR8 | no_answer |
| FR9 | answer/origin/sources |
| FR10 | missing, invalid and empty PDF validation |

## Limitations and verification
One PDF at a time. Pages with embedded text use that text even if they also contain images. OCR accuracy depends on scan quality. A grader can miss evidence outside retrieved chunks or make mistakes. Citations are validated against retrieved IDs, not independently fact-checked. Provider model availability and dependency resolution must be checked locally. See TEST_REPORT.md for actual execution status. The notebook uses src/rag.py to avoid duplicated implementations.
