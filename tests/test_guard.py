import json
import os
from dotenv import load_dotenv
from src import config, generation

load_dotenv(os.path.expanduser("~/.env"), override=True)   # GROQ_API_KEY
guard = generation.load_llm(config.GUARD_MODEL)

blocked = 0
total = 0
for file in ["eval/questions_hard.json", "eval/questions_new.json"]:
    with open(file, encoding="utf-8") as f:
        questions = json.load(f)
    for q in questions:
        total += 1
        if generation.is_attack(guard, q["question"]):
            blocked += 1
            print("BLOCKED BY MISTAKE:", q["question"])

print("\nHonest questions blocked:", blocked, "out of", total)