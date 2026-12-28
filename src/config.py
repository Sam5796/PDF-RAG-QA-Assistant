# Clean-index check: MiniLM and bge-small gave identical ranks (96% / 0.87); bge-small kept for its 512-token limit
# EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

# Authority bonus added to the reranker score, by doc_type (SOPs are policy; tickets are examples)
SOURCE_BOOSTS = {"sop": 1.0}    # small tie-breaker: prefer SOPs when equally relevant (sweep: 0/1/2/4 all 96%, MRR 0.87-0.88)


ANSWER_MODEL = "openai/gpt-oss-120b"    # writes the answers
CHECK_MODEL = "openai/gpt-oss-20b"      # checks, rewrites and marks

MAX_GAP = 6      # drop sources that score more than 6 below the best one