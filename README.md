# AI Document Intelligence System (RAG)

A question-answering system that answers from your own PDF and Word documents using Retrieval-Augmented Generation (RAG). Everything runs locally: no cloud AI services, and your documents never leave your computer.

## How it works

1. Upload one or more PDF or DOCX files.
2. Text is extracted (PyPDF, python-docx) and split into overlapping chunks.
3. Each chunk is converted to a 384-number embedding (Sentence Transformers, `all-MiniLM-L6-v2`) and stored in ChromaDB.
4. When you ask a question, the 3 most similar chunks are retrieved.
5. If the best chunk scores below 0.20 similarity, the system replies that the answer was not found.
6. Otherwise the chunks and question are sent to Llama 3.2 (3B) through Ollama, with an instruction to answer only from the excerpts.
7. The answer is shown with source file, chunk number and similarity score, and saved to the history.

## Features

- PDF and DOCX upload, single or multiple files
- Chunking with adjustable size and overlap
- Local embeddings and persistent vector storage
- Chat interface with source references
- Search in all documents or in one document
- Delete individual documents
- Saved question history (SQLite)
- Evaluation script with CSV output

## Tech stack

| Component | Technology |
|---|---|
| Language | Python 3.11 |
| Interface | Streamlit |
| PDF / Word extraction | PyPDF / python-docx |
| Embeddings | Sentence Transformers |
| Vector database | ChromaDB |
| Local LLM | Ollama, Llama 3.2 (3B) |
| History | SQLite |

## Project structure

```text
AI-Document-Intelligence/
├── app.py                 Streamlit interface and chat
├── document_processor.py  PDF and DOCX text extraction
├── chunker.py             Splitting text into chunks
├── embedder.py            Sentence Transformers embeddings
├── vector_store.py        ChromaDB storage and search
├── llm.py                 Prompt building and Ollama call
├── history.py             SQLite question history
├── evaluate.py            Evaluation script
├── test_questions.json    Evaluation questions
├── requirements.txt
├── uploads/
└── vector_db/             ChromaDB data (created automatically)
```

## Setup

1. Install [Python 3.11](https://www.python.org/downloads/) and [Ollama](https://ollama.com).
2. Download the model:

   ```bash
   ollama pull llama3.2:3b
   ```

3. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```

4. Install the packages:

   ```bash
   pip install -r requirements.txt
   ```

## Run

Make sure Ollama is running, then:

```bash
python -m streamlit run app.py
```

The app opens at http://localhost:8501. The first question is slow because the model loads into memory, and the embedding model (about 90 MB) downloads on first use.

## Evaluation

Put your own questions in `test_questions.json`, then run:

```bash
python evaluate.py
```

The script reports retrieval accuracy, answer accuracy, correct refusals and response time, and saves every result to `evaluation_results.csv`.

Result on a 12-question test of one DOCX document (6 answerable, 6 not in the document):

| Measure | Result |
|---|---|
| Retrieval accuracy | 6 of 6 |
| Answer accuracy | 6 of 6 |
| Correct refusals | 6 of 6 |
| Average response time | 13.4 s on a laptop CPU |

## Limitations

- Small test set (12 questions, one document).
- Scanned PDFs are not supported because they contain images, not text.
- Each question is answered on its own; follow-up questions do not use earlier context.
- Answers take about 12 to 15 seconds on a CPU.
- The 0.20 similarity cut-off was chosen on one document and may need tuning.

## Future work

OCR for scanned PDFs, conversation memory, re-ranking of retrieved chunks, and a larger evaluation set with a better answer-quality measure.
