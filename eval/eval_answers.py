import json
import os
from dotenv import load_dotenv
from src import assistant, retrieval

load_dotenv(os.path.expanduser("~/.env"), override=True)   # GROQ_API_KEY
tools = assistant.load_tools()

with open("eval/answers.json", encoding="utf-8") as f:
    questions = json.load(f)

correct = 0
for q in questions:
    result = assistant.ask(tools, q["question"], retrieval.ROLE_ACCESS[q["role"]])
    mark = tools["correctness_checker"].invoke({
        "question": q["question"],
        "expected": q["expected"],
        "answer": result["answer"],
    })
        # Old: if mark.strip().startswith("CORRECT"):
    if "VERDICT: CORRECT" in mark:
        correct += 1
    print("\n" + q["role"], ":", q["question"])
    print("ANSWER:", result["answer"])
    print("MARKS:", mark)

print("\nCORRECT:", correct, "out of", len(questions))