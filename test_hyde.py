import os
from dotenv import load_dotenv
from src import generation, query
from src.pipeline import SearchPipeline

load_dotenv(os.path.expanduser("~/.env"), override=True)   # GROQ_API_KEY

llm = generation.load_llm()
hyde = query.build_hyde(llm)

question = "who can ok putting a held lot back on the shelf"
guess = hyde.invoke({"question": question})

print("QUESTION:", question)
print("GUESS:", guess)

pipeline = SearchPipeline()
evidence = "Only QA may release"      # exact words from the real SOP

print("\nSearching with the QUESTION:")
results = pipeline.search(question, k=20)
for rank, doc in enumerate(results, start=1):
    if evidence in doc.page_content:
        print("   real SOP found at rank", rank)

print("\nSearching with the GUESS:")
results = pipeline.search(guess, k=20)
for rank, doc in enumerate(results, start=1):
    if evidence in doc.page_content:
        print("   real SOP found at rank", rank)