import json
import os
from dotenv import load_dotenv
from src import generation, query
from src.pipeline import SearchPipeline

load_dotenv(os.path.expanduser("~/.env"), override=True)   # GROQ_API_KEY
K = 4
pipeline = SearchPipeline()
rewriter = query.build_rewriter(generation.load_llm())


# Same function as in eval_hard.py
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


# for file in ["eval/questions_hard.json", "eval/questions_new.json"]:
for file in ["eval/questions.json"]:
    with open(file, encoding="utf-8") as f:
        questions = json.load(f)

    print("\n=====", file, "=====")
    old_hits = 0
    new_hits = 0
    for q in questions:
        rewritten = query.rewrite(rewriter, q["question"])
        old_rank = get_rank(pipeline.search(q["question"], k=20), q["evidence"])
        new_rank = get_rank(pipeline.search(rewritten, k=20), q["evidence"])

        if old_rank <= K:
            old_hits += 1
        if new_rank <= K:
            new_hits += 1

        print("\n" + q["question"])
        print("   ->", rewritten)
        print("   original", old_rank, "| rewritten", new_rank)

    print("\nIN TOP 4: original", old_hits, "| rewritten", new_hits, "| out of", len(questions))