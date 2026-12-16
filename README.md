# PDF RAG Q&A Assistant
**Live demo:** https://pdf-rag--question-answer.streamlit.app
Upload a PDF and ask questions about it. Answers come **only** from the document. If a question is outside the PDF's content, the assistant replies:

> *"Sorry, it is beyond the scope of the PDF."*

Built with LangChain, Hugging Face embeddings, Qdrant, Groq and Streamlit.

## Features

- **Upload any text-based PDF** and it's indexed automatically (pages → chunks → vectors)
- **Answers grounded in the PDF only**, with the **source page numbers** shown under each answer
- **Out-of-scope detection** in two layers: a relevance guardrail before the LLM and strict prompt rules inside it
- **Each PDF is processed once** and cached, so follow-up questions are fast

---

## How it works

```
PDF → load (PDFPlumber) → split into chunks → embed (MiniLM) → store (Qdrant)

question → input guardrail (retriever + score threshold)
              ├─ no relevant chunks → "Sorry, it is beyond the scope of the PDF."
              └─ relevant chunks    → prompt → LLM (Groq) → output parser → answer
```

Out-of-scope questions are handled in **two layers**:

1. **Input guardrail (before the LLM):** the retriever only returns chunks above a similarity threshold. If nothing passes, the app refuses immediately, without an LLM call.
2. **Prompt rules (inside the LLM):** the model is told to answer only from the retrieved context and to refuse otherwise. This catches questions that are related to the PDF but not actually answered by it.

---

## Tech stack and design choices

| Component | Choice | Why |
|---|---|---|
| PDF loader | `PDFPlumberLoader` | Text-based PDFs with important tables; keeps table text in better order than pypdf |
| Text splitter | `RecursiveCharacterTextSplitter` (800 / 120) | Respects paragraph and line breaks; 800 characters stays within MiniLM's ~256-token input limit, even for code-heavy text |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Free, fast on CPU, 384-dimensional vectors, no API key needed |
| Vector store | Qdrant (local mode, `langchain-qdrant`) | A real vector database with payload metadata and filtering; runs locally without Docker |
| Retriever | `similarity_score_threshold` (k=4) | The only option tested that returns nothing for unrelated questions |
| LLM | Groq `openai/gpt-oss-120b`, temperature 0 | Strong instruction following for the scope rule; fast inference |
| App | Streamlit with `@st.cache_resource` | Models load once; each uploaded PDF is indexed once and reused across questions |

### Retriever comparison

Tested on one in-scope question and one out-of-scope question:

| Retriever | "What is a tuple?" | "Who won the FIFA World Cup in 2022?" |
|---|---|---|
| similarity | Relevant pages | 4 irrelevant chunks |
| MMR | Swapped a relevant page for less relevant ones | 4 irrelevant chunks |
| **score threshold** | **Relevant pages** | **0 chunks (correctly blocked)** |

### Choosing the threshold

Raw cosine similarity on the test PDF: in-scope questions scored about 0.40–0.61, unrelated questions about 0.10. A raw cutoff of **0.30** separates them.

LangChain's threshold retriever rescales cosine scores to `(1 + score) / 2`, so the same cutoff is set as `score_threshold=0.65`.

---

## Test results

| Question | Expected | Result | Layer that handled it |
|---|---|---|---|
| How do for loops work? | Answer | ✅ Answered from the PDF | – |
| What is a tuple? | Answer | ✅ Answered from the PDF | – |
| Who won the FIFA World Cup in 2022? | Refuse | ✅ Refused | Input guardrail |
| How do I use pandas DataFrames? | Refuse | ✅ Refused | Input guardrail |
| What is Java? | Refuse (mentioned but not explained) | ✅ Refused | Prompt rules |
| Explain decorators in Python | Refuse (not in the PDF) | ✅ Refused | Prompt rules |

---

## Project structure

```
├── notebooks/
│   └── PDFAnlyzer.ipynb   # step-by-step pipeline: experiments, retriever comparison, tests
├── app.py                 # Streamlit app: upload → index → ask
├── requirements.txt       # pinned dependencies
└── README.md
```

PDFs (`data/`) and local vector data (`vectorstore/`) are kept out of Git.

---

## Setup

1. Create and activate an environment (Python 3.12):
   ```
   conda create -n aiml python=3.12
   conda activate aiml
   ```
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Create a `.env` file in your home directory with your Groq API key:
   ```
   GROQ_API_KEY=your_key_here
   ```
4. Run the app:
   ```
   streamlit run app.py
   ```
   Then open `http://localhost:8501`, upload a PDF and ask questions.

To explore the pipeline step by step, put a PDF in `data/` and run `notebooks/PDFAnlyzer.ipynb` from top to bottom.

---

## Limitations

- Scanned PDFs (images only) aren't supported; that would need OCR.
- Tables are extracted as flattened text, so complex tables may be answered less reliably.
- The threshold was tuned on one PDF and may need adjusting for others.

## Next steps

- Deploy to Streamlit Community Cloud
- Chat history for follow-up questions
- Output guardrail to check that answers are grounded in the retrieved chunks
- Try hybrid search (BM25 + vector) and `bge-small-en-v1.5` embeddings
