import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# ---------- 1. Environment ----------
load_dotenv(os.path.expanduser("~/.env"), override=True)   # local: reads ~/.env

try:                                                         # cloud: reads Streamlit Secrets
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    pass                                                     # no secrets file locally → ignore

# ---------- 2. Models (loaded once, cached) ----------
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

@st.cache_resource
def load_llm():
    return ChatGroq(model="openai/gpt-oss-120b", temperature=0)

embeddings = load_embeddings()
llm = load_llm()

# ---------- 3. PDF → vector store (once per uploaded file) ----------
@st.cache_resource(show_spinner="Reading and indexing the PDF...")
def build_vectorstore(file_bytes):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        pdf_path = tmp.name

    docs = PDFPlumberLoader(pdf_path).load()                 # Load
    os.remove(pdf_path)

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.split_documents(docs)                  # Split

    vectorstore = QdrantVectorStore.from_documents(          # Embed + store
        chunks,
        embedding=embeddings,
        location=":memory:",
        collection_name="uploaded_pdf"
    )
    return vectorstore, len(docs), len(chunks)

# ---------- 4. Prompt, parser, chain ----------
OUT_OF_SCOPE = "Sorry, it is beyond the scope of the PDF."

prompt = ChatPromptTemplate.from_template("""
You are an assistant that answers questions using ONLY the context below,
which comes from a PDF.

Rules:
- If the answer is in the context, answer clearly and concisely.
- If the context is empty or does not contain the answer, reply exactly:
  "Sorry, it is beyond the scope of the PDF."
- Do not use outside knowledge, even if you know the answer.

Context:
{context}

Question: {question}
""")

parser = StrOutputParser()
rag_chain = prompt | llm | parser

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

# ---------- 5. Input guardrail ----------
def input_guardrail(retriever, question):
    docs = retriever.invoke(question)
    if len(docs) == 0:
        return None          # blocked: nothing relevant in the PDF
    return docs              # allowed

# ---------- UI ----------
st.title("📄 PDF Q&A Assistant")
st.write("Upload a PDF and ask questions about it.")

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    vectorstore, n_pages, n_chunks = build_vectorstore(uploaded_file.getvalue())
    st.success(f"Indexed **{uploaded_file.name}**: {n_pages} pages → {n_chunks} chunks")

    retriever = vectorstore.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": 4, "score_threshold": 0.65}
    )

    question = st.text_input("Ask a question about the PDF")

    if question:
        with st.spinner("Thinking..."):
            docs = input_guardrail(retriever, question)
            if docs is None:
                answer = OUT_OF_SCOPE
            else:
                answer = rag_chain.invoke({
                    "context": format_docs(docs),
                    "question": question
                })

        st.markdown("### Answer")
        st.write(answer)

        if docs and answer != OUT_OF_SCOPE:
            pages = sorted({d.metadata["page"] + 1 for d in docs})   # +1: pages start at 0
            st.caption(f"Sources: page(s) {pages}")