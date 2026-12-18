import os
import json
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from langchain_community.document_loaders import Docx2txtLoader



# 1. Load: PDF file -> one document per page
def load_pdf(pdf_path):
    return PDFPlumberLoader(pdf_path).load()

# 1.1 Load: Word File -> One document for whole file
def load_docx(docx_path):
    return Docx2txtLoader(docx_path).load()

# 1.2 Load: every file in a folder -> one combined list
def load_folder(folder_path):
    all_docs = []
    for filename in sorted(os.listdir(folder_path)):
        path = os.path.join(folder_path, filename)
        if filename.endswith(".pdf"):
            all_docs.extend(load_pdf(path)) # load the PDF and add its pages to all_docs
        elif filename.endswith(".docx"):
            all_docs.extend(load_docx(path)) # load the Word file and add it to all_docs
    return all_docs

# 1.3 Metadata: attach catalog info (doc_id, title, access...) to every document
def add_metadata(docs, catalog_path):
    with open(catalog_path, encoding="utf-8") as f:
        catalog = json.load(f)
    for doc in docs:
        filename = os.path.basename(doc.metadata["source"])
        doc.metadata.update(catalog[filename])
    return docs

# 2. Split: pages -> chunks
def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    return splitter.split_documents(docs)


# 3. Embed + store: chunks -> Qdrant
def build_vectorstore(chunks, embeddings):
    return QdrantVectorStore.from_documents(
        chunks,
        embedding=embeddings,
        location=":memory:",
        collection_name="uploaded_pdf"
    )

# 3.1 Embed + store on disk: chunks -> saved Qdrant index
def save_vectorstore(chunks, embeddings):
    return QdrantVectorStore.from_documents(
        chunks,
        embedding=embeddings,
        path="vectorstore/halden_ridge",
        collection_name="halden_ridge",
        force_recreate=True
    )