import os
import streamlit as st
from dotenv import load_dotenv
from src import assistant, generation, query, retrieval
from src.pipeline import SearchPipeline

load_dotenv(os.path.expanduser("~/.env"), override=True)   # GROQ_API_KEY


# Load the slow things once, then reuse them
@st.cache_resource(show_spinner="Loading models...")
def load_everything():
    llm = generation.load_llm()
    return {
        "pipeline": SearchPipeline(),
        "chain": generation.build_chain(llm),
        "rewriter": query.build_rewriter(llm),
        "relevance_checker": generation.build_relevance_checker(llm),
        "grounded_checker": generation.build_checker(llm),
    }


tools = load_everything()

# ---------- What the user fills in ----------
st.title("Halden Ridge Assistant")
st.caption("Fictional company, synthetic data. Not for real-world use.")
role = st.selectbox("Your role", ["warehouse", "compliance"])
question = st.text_input("Ask a question")

if question:
    with st.spinner("Searching the documents..."):
        result = assistant.ask(tools, question, retrieval.ROLE_ACCESS[role])

    if result["new_question"]:
        st.info("The first search was not enough, so I also searched for: " + result["new_question"])

    st.markdown("### Answer")
    st.write(result["answer"].replace("$", "\\$"))      # stops $ from being shown as a math formula

    if result["docs"]:
        st.markdown("### Sources")
        for i, doc in enumerate(result["docs"], start=1):
            name = doc.metadata.get("ticket_id", doc.metadata["title"])
            with st.expander(f"[{i}] {name}"):
                st.text(doc.page_content)

        if "VERDICT: GROUNDED" in result["verdict"]:
            st.success("Checked: the answer is supported by the sources.")
        else:
            st.warning("Please check this answer against the sources:\n\n" + result["verdict"])