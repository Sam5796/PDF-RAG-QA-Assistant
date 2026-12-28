import os
import json
import pdfplumber
import csv
import shutil
import time
import numpy as np
from bs4 import BeautifulSoup
from groq import RateLimitError
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_community.document_loaders import Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from docx import Document as DocxFile
from docx.table import Table
from docx.text.paragraph import Paragraph
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# ========== TABLES (shared by Word and PDF) ==========

# Turn a table (list of rows, each a list of cell texts) into labelled lines
def rows_to_text(rows):
    # The document control block (Document number | SOP-... | Version | 1.3) is key-value pairs
    if rows[0][0] == "Document number":
        return "\n".join(f"{r[0]}: {r[1]} | {r[2]}: {r[3]}" for r in rows)

    # Normal table: first row = headers, every other row = one record
    header = rows[0]
    lines = []
    for row in rows[1:]:
        lines.append(" | ".join(f"{h}: {v}" for h, v in zip(header, row)))
    return "\n".join(lines)



# ---------- Old table_to_text (Word only, labelling logic inside) ----------
# def table_to_text(table):
#     rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
#     if rows[0][0] == "Document number":
#         return "\n".join(f"{r[0]}: {r[1]} | {r[2]}: {r[3]}" for r in rows)
#     header = rows[0]
#     lines = []
#     for row in rows[1:]:
#         lines.append(" | ".join(f"{h}: {v}" for h, v in zip(header, row)))
#     return "\n".join(lines)

# Word table -> list of rows -> labelled lines
def table_to_text(table):
    rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
    return rows_to_text(rows)


# PDF table -> list of rows -> labelled lines
def pdf_table_to_text(table_rows):
    rows = [[(cell or "").replace("\n", " ").strip() for cell in row] for row in table_rows]
    return rows_to_text(rows)


# ========== LOADING ==========

# 1. Load: PDF file -> one document per page (tables flattened line by line)
def load_pdf(pdf_path):
    return PDFPlumberLoader(pdf_path).load()


# 1 (v2) Load PDF keeping structure: text in order, tables as labelled rows
# def load_pdf_structured(pdf_path):
#     docs = []
#     with pdfplumber.open(pdf_path) as pdf:
#         for page_no, page in enumerate(pdf.pages):
#             tables = sorted(page.find_tables(), key=lambda t: t.bbox[1])
#             parts = []
#             top = 0
#             for t in tables:
#                 x0, t_top, x1, t_bottom = t.bbox
#                 if t_top > top:
#                     above = page.crop((0, top, page.width, t_top)).extract_text()
#                     if above and above.strip():
#                         parts.append(above.strip())
#                 parts.append(pdf_table_to_text(t.extract()))
#                 top = t_bottom
#             below = page.crop((0, top, page.width, page.height)).extract_text()
#             if below and below.strip():
#                 parts.append(below.strip())
#             docs.append(Document(
#                 page_content="\n\n".join(parts),
#                 metadata={"source": pdf_path, "page": page_no}
#             ))
#     return docs
# ---------- Old load_pdf_structured above: scanned pages came back empty, with no warning ----------

OCR_MIN_CHARS = 50     # fewer characters than this = treat the page as a scan
OCR_ENGINE = None      # loaded only when a scanned page appears


# OCR: picture of a page -> text, rebuilt line by line
def ocr_page(page):
    global OCR_ENGINE
    if OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR
        OCR_ENGINE = RapidOCR()

    image = np.array(page.to_image(resolution=200).original.convert("RGB"))
    result, _ = OCR_ENGINE(image)
    if not result:
        return ""
    
    pieces = sorted((box[0][1], box[0][0], text) for box, text, score in result)
    lines, last_top = [], None
    for top, left, text in pieces:
        if last_top is None or top - last_top > 20:
            lines.append([])
        lines[-1].append((left, text))
        last_top = top
    return "\n".join(" | ".join(text for left, text in sorted(line)) for line in lines)


# 1 (v3) Load PDF: tables as labelled rows; pages with almost no text go through OCR
def load_pdf_structured(pdf_path):
    docs = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_no, page in enumerate(pdf.pages):
            tables = sorted(page.find_tables(), key=lambda t: t.bbox[1])
            parts = []
            top = 0
            for t in tables:
                x0, t_top, x1, t_bottom = t.bbox
                if t_top > top:
                    above = page.crop((0, top, page.width, t_top)).extract_text()
                    if above and above.strip():
                        parts.append(above.strip())
                parts.append(pdf_table_to_text(t.extract()))
                top = t_bottom
            below = page.crop((0, top, page.width, page.height)).extract_text()
            if below and below.strip():
                parts.append(below.strip())

            text = "\n\n".join(parts)
            used_ocr = len(text) < OCR_MIN_CHARS      # your condition
            if used_ocr:
                text = ocr_page(page)
            docs.append(Document(
                page_content=text,
                metadata={"source": pdf_path, "page": page_no, "ocr": used_ocr}
            ))
    return docs


# 1.1 Load: Word file -> one document for the whole file (tables flattened, one cell per line)
def load_docx(docx_path):
    return Docx2txtLoader(docx_path).load()


# 1.1 (v2) Load Word file keeping structure: paragraphs in order, tables as labelled rows
def load_docx_structured(docx_path):
    d = DocxFile(docx_path)
    parts = []
    for block in d.element.body.iterchildren():
        if block.tag.endswith("}p"):
            text = Paragraph(block, d).text.strip()
            if text:
                parts.append(text)
        elif block.tag.endswith("}tbl"):
            parts.append(table_to_text(Table(block, d)))
    return [Document(page_content="\n\n".join(parts), metadata={"source": docx_path})]


# 1.4 Load customer tickets CSV: one row -> one document
def load_csv_tickets(csv_path):
    docs = []
    with open(csv_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            # TEXT: what gets embedded and searched (no contact details)
            text = (
                f"Ticket {row['ticket_id']} | Category: {row['category']} | "
                f"Customer: {row['customer']} | Warehouse: {row['warehouse']} | "
                f"Product: {row['product_code']} | Lot: {row['lot_number']}\n"
                f"Description: {row['description']}\n"
                f"Resolution: {row['resolution']}"
            )
            # METADATA: for filtering and citations (no contact details)
            metadata = {
                "source": csv_path,
                "ticket_id": row["ticket_id"],
                "created_date": row["created_date"],
                "customer": row["customer"],
                "warehouse": row["warehouse"],
                "product_code": row["product_code"],
                "lot_number": row["lot_number"],
                "category": row["category"],
                "status": row["status"],
            }
            docs.append(Document(page_content=text, metadata=metadata))
    return docs


# HTML table -> list of rows -> labelled lines (same rows_to_text as Word and PDF)
def html_table_to_text(html):
    soup = BeautifulSoup(html, "html.parser")
    rows = [[" ".join(cell.get_text(" ").split()) for cell in row.find_all(["td", "th"])]
            for row in soup.find_all("tr")]
    rows[0] = [h or "Item" for h in rows[0]]
    return rows_to_text(rows)


# 1.5 Load saved FDA labels: one label section -> one document
def load_fda_labels(json_path):
    with open(json_path, encoding="utf-8") as f:
        labels = json.load(f)
    docs = []
    for label in labels:
        brand = label["brand_name"]
        for name, texts in label["sections"].items():
            if name.endswith("_table"):
                continue
            tables = label["sections"].get(name + "_table", [])
            parts = texts + [html_table_to_text(t) for t in tables]
            section = name.replace("_", " ")
            docs.append(Document(page_content="\n\n".join(parts), metadata={
                "source": json_path,
                "doc_id": "FDA-" + brand.split()[0].upper(),
                "title": f"{brand} ({label['generic_name'].lower()}) FDA label: {section}",
                "section": section,
                "version": label["effective_date"],
            }))
    return docs



# Tag -> plain text with single spaces
def clean_text(tag):
    return " ".join(tag.get_text(" ").split())


# 1.6 Load an FAQ web page: keep only the article, one question -> one document
def load_html_faq(html_path):
    with open(html_path, encoding="utf-8") as f:
        soup = BeautifulSoup(f, "html.parser")
    main = soup.find("div", attrs={"role": "main"})

    docs = []
    for heading in main.find_all("h2"):
        parts = []
        for block in heading.find_next_siblings():
            if block.name == "h2":
                break
            if block.name in ("ul", "ol"):
                parts.append("\n".join("- " + clean_text(li) for li in block.find_all("li")))
            elif clean_text(block):
                parts.append(clean_text(block))
        docs.append(Document(
            page_content="\n\n".join(parts),
            metadata={"source": html_path, "title": f"DSCSA FAQ: {clean_text(heading)}"}
        ))
    return docs


# 1.2 Load: every file in a folder -> one combined list
def load_folder(folder_path):
    all_docs = []
    for filename in sorted(os.listdir(folder_path)):
        path = os.path.join(folder_path, filename)
        if filename.endswith(".pdf"):
            # Old: line by line, wrapped table cells get mixed up
            # all_docs.extend(load_pdf(path))
            # New: tables as labelled rows
            all_docs.extend(load_pdf_structured(path))
        elif filename.endswith(".docx"):
            # Old: plain text, table cells on separate lines
            # all_docs.extend(load_docx(path))
            # New: tables as labelled rows
            all_docs.extend(load_docx_structured(path))
        elif filename.endswith(".csv"):
            # New: customer tickets, one row per document
            all_docs.extend(load_csv_tickets(path))
        elif filename == "fda_labels.json":
            # New: FDA labels, one section per document (catalog.json is still skipped)
            all_docs.extend(load_fda_labels(path))
        elif filename.endswith(".html"):
            # New: FAQ web page, one question per document
            all_docs.extend(load_html_faq(path))
    return all_docs


# 1.3 Metadata: attach catalog info (doc_id, title, access...) to every document
def add_metadata(docs, catalog_path):
    with open(catalog_path, encoding="utf-8") as f:
        catalog = json.load(f)
    for doc in docs:
        filename = os.path.basename(doc.metadata["source"])
        doc.metadata.update(catalog[filename])
    return docs


# ========== SPLITTING ==========

# ---------- Old split_documents (size fixed at 800/120) ----------
# def split_documents(docs):
#     splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
#     return splitter.split_documents(docs)

# 2. Split: pages -> chunks (same defaults as before, but adjustable)
def split_documents(docs, size=800, overlap=120):
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    return splitter.split_documents(docs)

# 2.0b Semantic split: cut where the meaning changes most between neighboring lines
def split_semantic(docs, embeddings, cut_share=20, max_chars=1200):
    chunks = []
    for d in docs:
        lines = [line for line in d.page_content.split("\n") if line.strip()]
        groups = [[lines[0]]] if lines else []
        if len(lines) > 1:
            vectors = np.array(embeddings.embed_documents(lines))
            vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
            similarity = (vectors[:-1] * vectors[1:]).sum(axis=1)
            cutoff = np.percentile(similarity, cut_share)
            for line, sim in zip(lines[1:], similarity):
                if sim < cutoff:
                    groups.append([])
                groups[-1].append(line)
        chunks += [Document(page_content="\n".join(g), metadata=dict(d.metadata)) for g in groups]
    return split_documents(chunks, max_chars, 0)


# 2.0c Parent-child split: large parents for the LLM, small children for searching
def split_parent_child(docs, parent_size=1200, child_size=300):
    parents = split_documents(docs, parent_size, 0)
    for i, p in enumerate(parents):
        p.metadata["parent_id"] = i
    children = split_documents(parents, child_size, 45)
    return parents, children


# Old: lost the reranker's score
# def to_parents(children, parents):
#     ids = list(dict.fromkeys(c.metadata["parent_id"] for c in children))
#     return [parents[i] for i in ids]

# Replace each found child with its parent; the parent takes the score of its best child
def to_parents(children, parents):
    ids = []
    found = []
    for child in children:
        parent_id = child.metadata["parent_id"]
        if parent_id not in ids:
            ids.append(parent_id)
            parent = parents[parent_id]
            parent.metadata["score"] = child.metadata["score"]
            found.append(parent)
    return found


# 2.1 Contextual chunk headers: start each chunk's text with its document ID and title
def add_chunk_context(chunks):
    for c in chunks:
        m = c.metadata
        c.page_content = f"{m['doc_id']} - {m['title']}\n{c.page_content}"
    return chunks

# Prompt for contextual retrieval: whole document + one chunk -> 1-2 situating sentences
CONTEXT_PROMPT = ChatPromptTemplate.from_template("""
<document>
{document}
</document>

Here is a chunk from the document above:
<chunk>
{chunk}
</chunk>

Write 1-2 short sentences that situate this chunk within the document, to improve search retrieval.
Say which section or table it comes from and what kind of questions it answers.
Reply with only those sentences.
""")


# 2.2 LLM context: add a chunk-specific sentence to the top of every chunk
# def add_llm_context(chunks, docs, llm):
#     # Rebuild each document's full text (PDFs are split into pages, so join them)
#     full_text = {}
#     for d in docs:
#         source = d.metadata["source"]
#         full_text[source] = full_text.get(source, "") + d.page_content + "\n\n"

#     chain = CONTEXT_PROMPT | llm | StrOutputParser()
#     for i, c in enumerate(chunks, start=1):
#         context = chain.invoke({
#             "document": full_text[c.metadata["source"]],
#             "chunk": c.page_content
#         })
#         c.page_content = context.strip() + "\n" + c.page_content
#         print(f"Context added: {i}/{len(chunks)}")
#     return chunks


# ---------- Old add_llm_context above: no retry, stopped at Groq's 8,000 tokens/minute limit ----------

# 2.2 (v2) LLM context for SOP chunks only; waits and retries when Groq's rate limit is hit
def add_llm_context(chunks, docs, llm):
    # Rebuild each document's full text (PDFs are split into pages, so join them)
    full_text = {}
    for d in docs:
        source = d.metadata["source"]
        full_text[source] = full_text.get(source, "") + d.page_content + "\n\n"

    chain = CONTEXT_PROMPT | llm | StrOutputParser()
    sop_chunks = [c for c in chunks if c.metadata.get("doc_type") == "sop"]

    for i, c in enumerate(sop_chunks, start=1):
        inputs = {"document": full_text[c.metadata["source"]], "chunk": c.page_content}
        for attempt in range(8):
            try:
                context = chain.invoke(inputs)
                break
            except RateLimitError:
                if attempt == 7:
                    raise
                print("Rate limit reached, waiting 15 seconds...")
                time.sleep(15)
        c.page_content = context.strip() + "\n" + c.page_content
        print(f"Context added: {i}/{len(sop_chunks)}")
    return chunks

# ========== STORING ==========

# 3. Embed + store in memory: used by the basic app (app.py)
def build_vectorstore(chunks, embeddings):
    return QdrantVectorStore.from_documents(
        chunks,
        embedding=embeddings,
        location=":memory:",
        collection_name="uploaded_pdf"
    )


# ---------- Old save_vectorstore (force_recreate did not clear old points: 559 stored vs 56 chunks) ----------
# def save_vectorstore(chunks, embeddings):
#     return QdrantVectorStore.from_documents(
#         chunks,
#         embedding=embeddings,
#         path="vectorstore/halden_ridge",
#         collection_name="halden_ridge",
#         force_recreate=True
#     )

# 3.1 Embed + store on disk: delete the old index folder first, so every build starts empty
def save_vectorstore(chunks, embeddings, path="vectorstore/halden_ridge"):
    shutil.rmtree(path, ignore_errors=True)
    return QdrantVectorStore.from_documents(
        chunks,
        embedding=embeddings,
        path=path,
        collection_name="halden_ridge"
    )

# ========== SAVING CHUNKS ==========

# 4. Save the final chunks to a file, so every script uses exactly the same text
def save_chunks(chunks, path="vectorstore/chunks.json"):
    data = [{"page_content": c.page_content, "metadata": c.metadata} for c in chunks]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# 4.1 Load the saved chunks back as LangChain Documents
def load_chunks(path="vectorstore/chunks.json"):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return [Document(page_content=d["page_content"], metadata=d["metadata"]) for d in data]
