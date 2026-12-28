import json
import os
from dotenv import load_dotenv
from src import assistant, retrieval

load_dotenv(os.path.expanduser("~/.env"), override=True)

with open("eval/answers.json", encoding="utf-8") as f:
    items = json.load(f)

tools = assistant.load_tools()
saved = []

for item in items:
    question = item["question"]
    expected = item["expected"]
    allowed = retrieval.ROLE_ACCESS[item["role"]]

    result = assistant.ask(tools, question, allowed)

    # Keep only the text of each source
    sources = []
    for doc in result["docs"]:
        sources.append(doc.page_content)

    saved.append({
        "question": question, 
        "expected": expected,
        "answer": result["answer"],
        "sources": sources,
    })
    print(len(sources), "sources |", question)

with open("eval/ragas_answers.json", "w", encoding="utf-8") as f:
    json.dump(saved, f, indent=2, ensure_ascii=False)