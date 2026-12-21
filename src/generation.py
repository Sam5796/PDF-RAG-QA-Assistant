from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

NOT_FOUND = "I couldn't find this in the documents available to you."

# Same LLM as the basic app
def load_llm():
    return ChatGroq(model="openai/gpt-oss-120b", temperature=0)

# Number each chunk and label it with its document, so the LLM can cite it
def format_context(docs):
    parts = []
    for i, d in enumerate(docs, start=1):
        m = d.metadata
        where = f"page {m['page'] + 1}" if "page" in m else "Word document"
        parts.append(f"[{i}] {m['doc_id']} - {m['title']} ({where})\n{d.page_content}")
    return "\n\n".join(parts)

PROMPT = ChatPromptTemplate.from_template("""
You are the operations assistant for Halden Ridge Health Supply.
Answer using ONLY the numbered sources below.

Rules:
- After every fact, cite its source number in square brackets, e.g. [1] or [2][3].
- If the sources do not contain the answer, reply exactly:
  "I couldn't find this in the documents available to you."
- Do not use outside knowledge.
- Be concise. Use short numbered steps if the answer is a procedure.

Sources:
{context}

Question: {question}
""")


# prompt -> LLM -> plain text, same chain pattern as the basic app
def build_chain(llm):
    return PROMPT | llm | StrOutputParser()


def answer(chain, question, docs):
    return chain.invoke({"context": format_context(docs), "question": question})

CHECK_PROMPT = ChatPromptTemplate.from_template("""
You are checking an answer for groundedness.
Compare EVERY claim in the answer with the numbered sources.
A claim is supported only if the sources state it. A vaguer or weaker version
of a stated requirement counts as NOT supported.

Sources:
{context}

Answer:
{answer}

Reply in exactly this format:
VERDICT: GROUNDED or PARTIAL or NOT_GROUNDED
UNSUPPORTED:
- <unsupported claim, and what the source actually says>
(write "- none" if every claim is supported)
""")


# Judge chain: same pattern as the answer chain, different prompt
def build_checker(llm):
    return CHECK_PROMPT | llm | StrOutputParser()


def check_groundedness(checker, answer_text, docs):
    if answer_text.strip() == NOT_FOUND:
        return "VERDICT: GROUNDED\nUNSUPPORTED:\n- none"
    return checker.invoke({"context": format_context(docs), "answer": answer_text})

