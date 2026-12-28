import asyncio
import json
import os

os.environ["RAGAS_DO_NOT_TRACK"] = "true"      # don't send usage data to RAGAS

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

load_dotenv(os.path.expanduser("~/.env"), override=True)

# The judge: Groq's big model
client = AsyncOpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
    max_retries=8,
)
judge = llm_factory("openai/gpt-oss-120b", client=client, max_tokens=2048, reasoning_effort="low")
embeddings = HuggingFaceEmbeddings(model="BAAI/bge-small-en-v1.5")

# The four scores
faithfulness = Faithfulness(llm=judge)
relevancy = AnswerRelevancy(llm=judge, embeddings=embeddings, strictness=1)
recall = ContextRecall(llm=judge)
precision = ContextPrecision(llm=judge)


async def mark(item):
    question = item["question"]
    expected = item["expected"]
    answer = item["answer"]
    sources = item["sources"]

    f = await faithfulness.ascore(user_input=question, response=answer, retrieved_contexts=sources)
    a = await relevancy.ascore(user_input=question, response=answer)
    r = await recall.ascore(user_input=question, retrieved_contexts=sources, reference=expected)
    p = await precision.ascore(user_input=question, reference=expected, retrieved_contexts=sources)

    return [f.value, a.value, r.value, p.value]


async def main():
    with open("eval/ragas_answers.json", encoding="utf-8") as file:
        items = json.load(file)

    all_scores = []
    print("faithful  relevant  recall  precision")

    for item in items:
        if len(item["sources"]) == 0:
            print("skipped (the assistant refused) |", item["question"])
            continue

        scores = await mark(item)
        all_scores.append(scores)
        print(f"{scores[0]:.2f}      {scores[1]:.2f}      {scores[2]:.2f}    {scores[3]:.2f}   | {item['question']}")

    print("\nAverages")
    names = ["Faithfulness", "Answer relevancy", "Context recall", "Context precision"]
    for i in range(4):
        total = 0
        for scores in all_scores:
            total = total + scores[i]
        print(f"{names[i]}: {total / len(all_scores):.2f}")


asyncio.run(main())