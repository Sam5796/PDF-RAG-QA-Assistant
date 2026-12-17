from langchain_community.document_loaders import PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore


# 1. Load: PDF file -> one document per page
def load_pdf(pdf_path):
    return PDFPlumberLoader(pdf_path).load()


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