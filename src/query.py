from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# REWRITE_PROMPT = ChatPromptTemplate.from_template("""
# Rewrite an employee's question so it is easier to search in company documents.

# Rules:
# - Write one clear, complete question. Fix spelling and slang.
# - Use company terms where they fit: temperature excursion, quarantine, lot, release,
#   Quality Assurance (QA), Return Authorization (RA) number, recall, controlled substance.
# - Keep every product name, code, number and place exactly as written.
# - Do not answer the question and do not add facts.
# - Reply with only the rewritten question.

# Question: {question}
# """)

REWRITE_PROMPT = ChatPromptTemplate.from_template("""
Rewrite an employee's question so it is easier to search in company documents.

Company terms and what they mean:
- Temperature excursion: any reading outside the product's storage range.
- Quarantine: a status that blocks a lot from being picked, shipped or returned until QA decides.
- Release: QA's decision to put a quarantined lot back into stock.
- Return Authorization (RA) number: approval a customer needs before sending a product back.
- Short-dated: less than 6 months to expiry.
- Mock recall: a test that checks how fast a lot can be traced.
- Theft or significant loss: controlled substances that cannot be accounted for.

Rules:
- If the employee describes one of these in other words, use the company term.
- Write one clear, complete question. Fix spelling and slang.
- Keep every product name, code, number and place exactly as written.
- Do not answer the question. Do not add anything the employee did not ask about.
- Reply with only the rewritten question.

Question: {question}
""")


# prompt -> LLM -> text, the same pattern as your answer chain
def build_rewriter(llm):
    return REWRITE_PROMPT | llm | StrOutputParser()


def rewrite(rewriter, question):
    return rewriter.invoke({"question": question}).strip()


HYDE_PROMPT = ChatPromptTemplate.from_template("""
Write 2-3 sentences that could appear in a company procedure
and that answer the question below. You may guess.
Use formal company words, not slang.
Reply with only those sentences.

Question: {question}
""")


# prompt -> LLM -> text
def build_hyde(llm):
    return HYDE_PROMPT | llm | StrOutputParser()