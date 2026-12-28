import json
from src.pipeline import SearchPipeline

pipeline = SearchPipeline()

with open("eval/questions.json", encoding="utf-8") as f:
    questions = json.load(f)

for q in questions[:8]:
    print("\n" + q["question"])
    for doc in pipeline.search(q["question"], k=4):
        score = round(doc.metadata["score"], 1)
        mark = ""
        if q["evidence"] in doc.page_content:
            mark = "<-- has the answer"
        print("  ", score, "|", doc.metadata["doc_id"], "|", len(doc.page_content), "characters", mark)
        