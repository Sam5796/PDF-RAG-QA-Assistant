import json
import math
from src.pipeline import SearchPipeline

K = 4
pipeline = SearchPipeline()

with open("eval/questions.json", encoding="utf-8") as f:
    questions = json.load(f)

recall = 0
precision = 0
mrr = 0
ndcg = 0

for q in questions:
    results = pipeline.search(q["question"], k=K)

    # Where is the right text?
    rank = None
    for rank_no, doc in enumerate(results, start=1):
        if q["evidence"] in doc.page_content:
            rank = rank_no
            break

    # How many results come from the right document?
    from_right_doc = 0
    for doc in results:
        if q["source"] in doc.metadata["source"]:
            from_right_doc += 1

    precision += from_right_doc / K
    if rank is not None:
        recall += 1
        mrr += 1 / rank
        ndcg += 1 / math.log2(rank + 1)

n = len(questions)
print(f"Recall@{K}:    {recall / n:.2f}")
print(f"Precision@{K}: {precision / n:.2f}")
print(f"MRR:         {mrr / n:.2f}")
print(f"NDCG@{K}:      {ndcg / n:.2f}")