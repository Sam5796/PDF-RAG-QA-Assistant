from src import generation

docs = ["source one", "source two", "source three"]      # 3 sources
text = "Quarantine the lot. [1] Attach a label. [6] Notify QA. [3] See the steps. [7.2]"

print(generation.remove_bad_citations(text, docs))