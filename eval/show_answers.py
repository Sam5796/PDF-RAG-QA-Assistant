import json

with open("eval/ragas_answers.json", encoding="utf-8") as f:
    items = json.load(f)

columbus = items[4]
oxavane = items[5]

print("QUESTION:", columbus["question"])
print("EXPECTED:", columbus["expected"])
print("ANSWER:", columbus["answer"])
for source in columbus["sources"]:
    print("\nSOURCE:", source)

print("\n==============================\n")

print("QUESTION:", oxavane["question"])
print("ANSWER:", oxavane["answer"])