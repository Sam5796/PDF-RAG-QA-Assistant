import json
from src.pipeline import SearchPipeline

pipeline = SearchPipeline()


def has_evidence(docs, evidence):
    for doc in docs:
        if evidence in doc.page_content:
            return True
    return False


for file in ["eval/questions.json", "eval/questions_new.json"]:
    with open(file, encoding="utf-8") as f:
        questions = json.load(f)

    before_chars = 0
    after_chars = 0
    lost = 0
    for q in questions:
        before = pipeline.search(q["question"], k=4)
        after = pipeline.get_context(q["question"])

        for doc in before:
            before_chars += len(doc.page_content)
        for doc in after:
            after_chars += len(doc.page_content)

        if has_evidence(before, q["evidence"]) and not has_evidence(after, q["evidence"]):
            lost += 1
            print("LOST THE ANSWER:", q["question"])

    n = len(questions)
    print("\n" + file)
    print("   average text before:", before_chars // n, "characters")
    print("   average text after: ", after_chars // n, "characters")
    print("   answers lost:", lost)