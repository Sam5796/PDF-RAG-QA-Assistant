import os
from dotenv import load_dotenv
from src import assistant, generation, retrieval

load_dotenv(os.path.expanduser("~/.env"), override=True)   # GROQ_API_KEY
tools = assistant.load_tools()

tests = [
    ("warehouse", "A refrigerated shipment arrived at 11°C. What should we do?", "should be True"),
    ("compliance", "We think some Oxavane tablets were stolen. What needs to be done?", "should be True"),
    ("warehouse", "a pharmacy suddenly wants ten times what they usually buy", "should be False"),
    ("warehouse", "What is the wifi password for the warehouse?", "should be False"),
]

for role, question, expected in tests:
        # Old: docs = tools["pipeline"].search(question, allowed=retrieval.ROLE_ACCESS[role])
    docs = tools["pipeline"].get_context(question, allowed=retrieval.ROLE_ACCESS[role])
    print("\n" + role, ":", question, "(" + expected + ")")
    for i in range(3):
        print("   run", i + 1, ":", generation.has_answer(tools["relevance_checker"], question, docs))