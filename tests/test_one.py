import os
from dotenv import load_dotenv
from src import assistant, retrieval

load_dotenv(os.path.expanduser("~/.env"), override=True)   # GROQ_API_KEY
tools = assistant.load_tools()

question = "We think some Oxavane tablets were stolen. What needs to be done?"

for i in range(3):
    print("\n===== run", i + 1, "=====")
    result = assistant.ask(tools, question, retrieval.ROLE_ACCESS["compliance"])
    print("Sources:", [d.metadata["doc_id"] for d in result["docs"]])
    print(result["answer"][:200])