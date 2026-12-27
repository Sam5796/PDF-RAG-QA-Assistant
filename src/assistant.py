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


from src import generation, query


def ask(pipeline, chain, rewriter, relevance_checker, question, allowed=None):
    # First try: the employee's own words
    docs = pipeline.search(question, allowed=allowed)

    if not generation.has_answer(relevance_checker, question, docs):
        # Second try: reword the question and search again
        new_question = query.rewrite(rewriter, question)
        print("   Sources did not match. Trying again with:", new_question)
        docs = pipeline.search(new_question, allowed=allowed)

        if not generation.has_answer(relevance_checker, question, docs):
            return generation.NOT_FOUND, []

    return generation.answer(chain, question, docs), docs