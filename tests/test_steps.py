import os
from dotenv import load_dotenv
from src import assistant, retrieval

load_dotenv(os.path.expanduser("~/.env"), override=True)

tools = assistant.load_tools()
allowed = retrieval.ROLE_ACCESS["compliance"]

questions = [
    "We think some Oxavane tablets were stolen. What needs to be done?",
    "A refrigerated shipment arrived at 11°C. What should we do?",
]

for question in questions:
    result = assistant.ask(tools, question, allowed)
    print("\nQUESTION:", question)
    print(result["answer"])
    print("CHECK:", result["verdict"])
    