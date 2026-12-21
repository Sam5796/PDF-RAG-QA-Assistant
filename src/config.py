# One place for settings shared by every script
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# Previous: "sentence-transformers/all-MiniLM-L6-v2" (256-token limit)

# Authority bonus added to the reranker score, by doc_type (SOPs are policy; tickets are examples)
SOURCE_BOOSTS = {"sop": 1.0}    # small tie-breaker: prefer SOPs when equally relevant (sweep: 0/1/2/4 all 96%, MRR 0.87-0.88)