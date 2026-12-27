import json
import os
from dotenv import load_dotenv
from src import generation, query, retrieval
from src.pipeline import SearchPipeline

load_dotenv(os.path.expanduser("~/.env"), override=True)   # GROQ_API_KEY
K = 4
pipeline = SearchPipeline()
rewriter = query.build_rewriter(generation.load_llm())
hyde = query.build_hyde(generation.load_llm())

with open("eval/questions_hard.json", encoding="utf-8") as f:
    questions = json.load(f)


# Worst rank among the evidence pieces (99 = not found): same loop as before
def get_rank(results, evidence):
    if isinstance(evidence, str):
        evidence = [evidence]
    worst_rank = 0
    for piece in evidence:
        rank = 99
        for rank_no, doc in enumerate(results, start=1):
            if piece in doc.page_content:
                rank = rank_no
                break
        worst_rank = max(worst_rank, rank)
    return worst_rank


ranks = {"original": [], "rewritten": [], "both (RRF)": [], "best score": [], "HyDE": []}

for q in questions:
    new_question = query.rewrite(rewriter, q["question"])
    list_1 = pipeline.search(q["question"], k=20)
    list_2 = pipeline.search(new_question, k=20)
    list_3 = retrieval.rrf([list_1, list_2])
    list_4 = pipeline.search_multi([q["question"], new_question], k=20)
    guess = hyde.invoke({"question": q["question"]})
    list_5 = pipeline.search(guess, k=20)

    ranks["original"].append(get_rank(list_1, q["evidence"]))
    ranks["rewritten"].append(get_rank(list_2, q["evidence"]))
    ranks["both (RRF)"].append(get_rank(list_3, q["evidence"]))
    ranks["best score"].append(get_rank(list_4, q["evidence"]))
    ranks["HyDE"].append(get_rank(list_5, q["evidence"]))

    print("\n" + q["question"])
    print("   ->", new_question)
    for name in ranks:
        print("  ", name, ranks[name][-1])

print()
for name in ranks:
    hits = sum(1 for r in ranks[name] if r <= K)
    mrr = sum(1 / r for r in ranks[name] if r < 99) / len(questions)
    print(f"{name:<10} Hit Rate@{K}: {hits}/{len(questions)} | MRR: {mrr:.2f}")