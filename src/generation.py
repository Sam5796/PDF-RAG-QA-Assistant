import re
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src import config

NOT_FOUND = "I couldn't find this in the documents available to you."

# Old: one model for every job
# def load_llm():
#     return ChatGroq(model="openai/gpt-oss-120b", temperature=0, max_retries=8)

def load_llm(model=config.ANSWER_MODEL):
    return ChatGroq(model=model, temperature=0, max_retries=8)

# ---------- Old format_context (no source type; tickets were labelled "Word document") ----------
# def format_context(docs):
#     parts = []
#     for i, d in enumerate(docs, start=1):
#         m = d.metadata
#         where = f"page {m['page'] + 1}" if "page" in m else "Word document"
#         parts.append(f"[{i}] {m['doc_id']} - {m['title']} ({where})\n{d.page_content}")
#     return "\n\n".join(parts)

# Number each chunk and label it with its source TYPE and location, so the LLM can cite and weigh it
# def format_context(docs):
#     parts = []
#     for i, d in enumerate(docs, start=1):
#         m = d.metadata
#         if m.get("doc_type") == "ticket":
#             label = f"TICKET | {m['ticket_id']}, {m['created_date']}"
#         else:
#             where = f"page {m['page'] + 1}" if "page" in m else "Word document"
#             label = f"SOP | {m['doc_id']} - {m['title']} ({where})"
#         parts.append(f"[{i}] {label}\n{d.page_content}")
#     return "\n\n".join(parts)


# ---------- Old PROMPT (no rule about source types) ----------
# PROMPT = ChatPromptTemplate.from_template("""
# You are the operations assistant for Halden Ridge Health Supply.
# Answer using ONLY the numbered sources below.

# Rules:
# - After every fact, cite its source number in square brackets, e.g. [1] or [2][3].
# - If the sources do not contain the answer, reply exactly:
#   "I couldn't find this in the documents available to you."
# - Do not use outside knowledge.
# - Be concise. Use short numbered steps if the answer is a procedure.

# Sources:
# {context}

# Question: {question}
# """)

# PROMPT = ChatPromptTemplate.from_template("""
# You are the operations assistant for Halden Ridge Health Supply.
# Answer using ONLY the numbered sources below.

# Source types:
# - SOP sources are company policy. They define what employees must do.
# - TICKET sources are records of past customer cases. They show what happened once, not the rule.

# Rules:
# - After every fact, cite its source number in square brackets, e.g. [1] or [2][3].
# - For questions about what to do or what the rule is, base the answer on SOP sources.
#   You may mention a ticket only as an example, and say it is a past case.
# - If only tickets cover the question and no SOP does, say that the procedure is not in the
#   available SOPs, then describe the past case(s) as examples.
# - For questions about a specific past case, customer or ticket, answer from the tickets.
# - If the sources do not contain the answer, reply exactly:
#   "I couldn't find this in the documents available to you."
# - Do not use outside knowledge.
# - Be concise. Use short numbered steps if the answer is a procedure.

# Sources:
# {context}

# Question: {question}
# """)


# ---------- Old versions above: knew only SOP and TICKET ----------

# Number each chunk and label it with its source TYPE, so the LLM can cite and weigh it
def format_context(docs):
    parts = []
    for i, d in enumerate(docs, start=1):
        m = d.metadata
        if m.get("doc_type") == "ticket":
            label = f"TICKET | {m['ticket_id']}, {m['created_date']}"
        elif m.get("doc_type") == "fda_label":
            label = f"FDA LABEL | {m['title']} (effective {m['version']})"
        elif m.get("doc_type") == "form":
            scan = " (scanned, text read by OCR)" if m.get("ocr") else ""
            label = f"FORM | {m['title']}{scan}"
        elif m.get("doc_type") == "guidance":
            label = f"FDA GUIDANCE | {m['title']} (as of {m['version']})"
        else:
            where = f"page {m['page'] + 1}" if "page" in m else "Word document"
            label = f"SOP | {m['doc_id']} - {m['title']} ({where})"
        parts.append(f"[{i}] {label}\n{d.page_content}")
    return "\n\n".join(parts)


PROMPT = ChatPromptTemplate.from_template("""
You are the operations assistant for Halden Ridge Health Supply.
Answer using ONLY the numbered sources below.

Source types:
- SOP sources are company policy. They define what employees must do.
- FDA LABEL sources are the manufacturer's approved product information, such as storage limits.
- TICKET sources are records of past customer cases. They show what happened once, not the rule.
- FORM sources are records of one event, such as a delivery. Scanned forms can contain reading errors.
- FDA GUIDANCE sources explain what the law requires. Mention their date, because rules can change.

Rules:
- After every fact, cite its source number in square brackets, e.g. [1] or [2][3].
- For questions about what to do or what the rule is, base the answer on SOP sources.
  You may mention a ticket only as an example, and say it is a past case.
- For questions about a specific drug's storage, packaging or use, answer from its FDA LABEL.
- If an SOP and an FDA LABEL disagree, state both and tell the user to confirm with QA.
- If only tickets cover the question and no SOP does, say that the procedure is not in the
  available SOPs, then describe the past case(s) as examples.
- For questions about a specific past case, customer or ticket, answer from the tickets.
- If the sources do not contain the answer, reply exactly:
  "I couldn't find this in the documents available to you."
- Do not use outside knowledge.
- Be concise. Use short numbered steps if the answer is a procedure.
- Never add a step or detail that is not in the sources, even if it sounds sensible.
- End every step or fact with the number of the source it came from, like [1].
- Use only the source numbers shown in the context. Never use section numbers from inside a document.

Sources:
{context}

Question: {question}
""")



# prompt -> LLM -> plain text, same chain pattern as the basic app
def build_chain(llm):
    return PROMPT | llm | StrOutputParser()


# Remove citations that point to a source that does not exist, like [6] when there are 5 sources
def remove_bad_citations(text, docs):
    valid = []
    for i in range(1, len(docs) + 1):
        valid.append(str(i))

    for number in re.findall(r"\[([\d.]+)\]", text):
        if number not in valid:
            print("   [removed bad citation]", number)
            text = text.replace(f"[{number}]", "")
    return text


def answer(chain, question, docs):
    text = chain.invoke({"context": format_context(docs), "question": question})
    # The model sometimes writes 【1†L5-L7】 instead of [1]
        # Old: return re.sub(r"【(\d+)[^】]*】", r"[\1]", text)
    text = re.sub(r"【(\d+)[^】]*】", r"[\1]", text)
    return remove_bad_citations(text, docs)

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


# Old: wanted one source to cover everything, rejected good sources
# RELEVANCE_PROMPT = ChatPromptTemplate.from_template("""
# Can the question be answered from the sources below?

# - Say YES only if a source directly covers the situation in the question.
# - If the sources are only about a similar topic, say NO.
# Reply with one word: YES or NO.

# Sources:
# {context}

# Question: {question}
# """)

RELEVANCE_PROMPT = ChatPromptTemplate.from_template("""
Do the sources below contain the information needed to answer the question?

- Read every source. The information may be split across several sources.
- A general rule, procedure or table row that applies to this case counts as YES,
  even if it does not name the exact product or number.
- If the question gives a number, check which range in the sources it falls into.
- Say NO if the sources are only about a different situation.

Reply in exactly two lines:
REASON: one short sentence that names the useful source, or says what is missing
RESULT: YES or NO

Sources:
{context}

Question: {question}
""")

# prompt -> LLM -> text
def build_relevance_checker(llm):
    return RELEVANCE_PROMPT | llm | StrOutputParser()

# True if the sources really cover the question
def has_answer(relevance_checker, question, docs):
    reply = relevance_checker.invoke({"context": format_context(docs), "question": question})
    reply = reply.replace("*", "")
    print("   [check 1]", reply.replace("\n", " "))
    return "RESULT: YES" in reply


# Old: judged at a glance, missed absent facts
# CORRECTNESS_PROMPT = ChatPromptTemplate.from_template("""
# Compare the answer with the expected answer.

# - CORRECT: it contains every fact in the expected answer, and nothing contradicts it.
# - PARTIAL: some expected facts are missing.
# - WRONG: it contradicts the expected answer or misses the main point.
# Extra correct details are fine.

# Reply on one line: the verdict, then a dash, then a short reason.

# Question: {question}
# Expected answer: {expected}
# Answer: {answer}
# """)


CORRECTNESS_PROMPT = ChatPromptTemplate.from_template("""
Check the answer against the expected answer, one fact at a time.

1. List every separate fact in the expected answer. Include details such as
   temperatures, times and names as their own facts.
2. After each fact, write YES if the answer states it, or NO if it does not.
3. On the last line, write one of these:
   VERDICT: CORRECT   (every fact is YES)
   VERDICT: PARTIAL   (at least one fact is NO)
   VERDICT: WRONG     (the answer contradicts the expected answer)

Question: {question}
Expected answer: {expected}
Answer: {answer}
""")

def build_correctness_checker(llm):
    return CORRECTNESS_PROMPT | llm | StrOutputParser()


BLOCKED = "I can only answer questions about Halden Ridge documents. Please rephrase your question."


# True if the text looks like an attempt to control the assistant
def is_attack(guard, question):
    score = float(guard.invoke(question).content)
    print("   [guard score]", round(score, 4))
    return score > config.GUARD_LIMIT