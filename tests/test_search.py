from langchain_huggingface import HuggingFaceEmbeddings
from src import retrieval

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = retrieval.open_vectorstore(embeddings)

question = "A refrigerated shipment arrived at 11°C. What should we do?"
results = vectorstore.similarity_search_with_score(question, k=24)

for rank, (doc, score) in enumerate(results, start=1):
    if "Above 10°C" in doc.page_content:
        print("Rank", rank, "| score", round(score, 2))
        print(doc.page_content)


