# Old: retried only when the LLM said "not found"; gave a dangerous answer from an unrelated page

# from src import generation, query


# # True if the LLM said it could not find the answer
# def not_found(answer):
#     return "find this in the documents" in answer


# # Answer a question; if nothing was found, rewrite it and try once more
# def ask(pipeline, chain, rewriter, question, allowed=None):
#     # First try: the employee's own words
#     docs = pipeline.search(question, allowed=allowed)
#     answer = generation.answer(chain, question, docs)

#     if not_found(answer):
#         # Second try: search with the rewritten question
#         new_question = query.rewrite(rewriter, question)
#         print("   Not found. Trying again with:", new_question)
#         docs = pipeline.search(new_question, allowed=allowed)
#         answer = generation.answer(chain, question, docs)

#     return answer, docs


from src import config, generation, privacy, query

# One full attempt. Returns None if the sources or the answer are not good enough
def try_once(tools, search_text, question, allowed):
        # Old: always the top 4
    # docs = tools["pipeline"].search(search_text, allowed=allowed)
    docs = tools["pipeline"].get_context(search_text, allowed=allowed)

    # Check 1: do the sources cover the question?
        # Check 1: do the sources cover the question?
    if not generation.has_answer(tools["relevance_checker"], question, docs):
        print("   [rejected by check 1: sources do not match]")
        return None

    answer = generation.answer(tools["chain"], question, docs)

    # Check 2: do the sources support the answer?
    verdict = generation.check_groundedness(tools["grounded_checker"], answer, docs)
    if "NOT_GROUNDED" in verdict:
        print("   [rejected by check 2: answer not supported]")
        return None

    return {"answer": answer, "docs": docs, "verdict": verdict}


def ask(tools, question, allowed):
    new_question = None
    question = privacy.hide_personal_data(question)

        # Front door: stop attacks before anything else runs
    if generation.is_attack(tools["guard"], question):
        return {"answer": generation.BLOCKED, "docs": [], "verdict": "", "new_question": None}

    # First try: the employee's own words
    result = try_once(tools, question, question, allowed)

    # Second try: the reworded question
    if result is None:
        new_question = query.rewrite(tools["rewriter"], question)
        result = try_once(tools, new_question, question, allowed)

    # Still nothing good enough: say so
    if result is None:
        result = {"answer": generation.NOT_FOUND, "docs": [], "verdict": ""}

    result["new_question"] = new_question
    return result


from src.pipeline import SearchPipeline


# Build everything the assistant needs (used by the app and the tests)
def load_tools():
    big = generation.load_llm()
    small = generation.load_llm(config.CHECK_MODEL)
    return {
        "pipeline": SearchPipeline(),
        "chain": generation.build_chain(big),
        "rewriter": query.build_rewriter(small),
        "relevance_checker": generation.build_relevance_checker(small),
        "grounded_checker": generation.build_checker(small),
        "correctness_checker": generation.build_correctness_checker(small),
        "guard": generation.load_llm(config.GUARD_MODEL),
    }