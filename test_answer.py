import os
from dotenv import load_dotenv
from src import generation, retrieval
from src.pipeline import SearchPipeline

load_dotenv(os.path.expanduser("~/.env"), override=True)   # GROQ_API_KEY

pipeline = SearchPipeline()
llm = generation.load_llm()
chain = generation.build_chain(llm)
checker = generation.build_checker(llm)

tests = [
    ("warehouse", "A refrigerated shipment arrived at 11°C. What should we do?"),
    ("warehouse", "We think some Oxavane tablets were stolen. What needs to be done?"),
    ("compliance", "We think some Oxavane tablets were stolen. What needs to be done?"),
]

for role, question in tests:
    top = pipeline.search(question, allowed=retrieval.ROLE_ACCESS[role])
    answer_text = generation.answer(chain, question, top)
    print(f"\n===== {role}: {question} =====")
    print("Sources:", [d.metadata.get("ticket_id", d.metadata["doc_id"]) for d in top])
    print(answer_text)
    print("\n--- Groundedness check ---")
    print(generation.check_groundedness(checker, answer_text, top))


