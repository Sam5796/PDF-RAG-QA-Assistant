import json
from langchain_huggingface import HuggingFaceEmbeddings
from src import retrieval

K = 4

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = retrieval.open_vectorstore(embeddings)

with open("eval/questions.json", encoding="utf-8") as f:
    questions = json.load(f)

hits = 0
for q in questions:
    results = vectorstore.similarity_search(q["question"], k=K)
    found =  any(q["evidence"] in doc.page_content for doc in results)   # True if ANY retrieved chunk contains q["evidence"]
    if found:
        hits += 1
    print("HIT " if found else "MISS", "|", q["question"])

print(f"Hit Rate@{K}: {hits}/{len(questions)} = {hits / len(questions):.0%}")