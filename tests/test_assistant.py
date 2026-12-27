import os
from dotenv import load_dotenv
from src import assistant, generation, query
from src.pipeline import SearchPipeline
from src import assistant, generation, query, retrieval

load_dotenv(os.path.expanduser("~/.env"), override=True)   # GROQ_API_KEY

pipeline = SearchPipeline()
llm = generation.load_llm()
chain = generation.build_chain(llm)
rewriter = query.build_rewriter(llm)
relevance_checker = generation.build_relevance_checker(llm)

tests = [
    ("warehouse", "the lot is parked in the system and I can't ship it, who decides?"),
    ("warehouse", "can we throw away the stuff that got too hot?"),
    ("warehouse", "who can ok putting a held lot back on the shelf"),
]

for role, question in tests:
    print("\n=====", role, ":", question, "=====")
    allowed = retrieval.ROLE_ACCESS[role]
    answer, docs = assistant.ask(pipeline, chain, rewriter, relevance_checker, question, allowed)
    print("Sources:", [d.metadata["doc_id"] for d in docs])
    print(answer)