from pathlib import Path

import streamlit as st

from app import PDF_PATH, ask_question


st.set_page_config(
    page_title="RAG Chatbot Demo",
    page_icon="📄",
    layout="wide",
)


EXAMPLE_QUERIES = [
    "What are the known strengths of generative AI?",
    "What are the known weak points of generative AI?",
    "When did the Dartmouth Workshop launch the era of AI?",
    "Who is the CEO of Tesla?",
]


def run_query(query: str) -> None:
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return

    st.session_state.messages.append({"role": "user", "content": cleaned_query})
    with st.spinner("Searching the handbook and generating a grounded answer..."):
        answer = ask_question(cleaned_query)
    st.session_state.messages.append({"role": "assistant", "content": answer})


if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello. I am ready to answer questions from the uploaded handbook. "
                "Ask about strengths, weak points, or factual details from the document."
            ),
        }
    ]


st.title("RAG Chatbot Demo")
st.caption("Document-grounded question answering over the Generative AI handbook")

left_col, right_col = st.columns([2.2, 1], gap="large")

with right_col:
    st.subheader("Knowledge Base")
    st.markdown(f"**Document**: `{Path(PDF_PATH).name}`")
    st.markdown("**Mode**: Pinecone + LangGraph + Groq")
    st.markdown(
        "**Behavior**:\n"
        "- retrieves document chunks first\n"
        "- answers only from retrieved context\n"
        "- rejects unsupported questions"
    )

    st.subheader("Try These")
    for idx, sample in enumerate(EXAMPLE_QUERIES):
        if st.button(sample, key=f"sample_{idx}", use_container_width=True):
            run_query(sample)

    if st.button("Clear Conversation", use_container_width=True):
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Conversation cleared. Ask another question from the handbook whenever you are ready."
                ),
            }
        ]
        st.rerun()

with left_col:
    chat_container = st.container(border=True)
    with chat_container:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    user_prompt = st.chat_input("Ask a question about the handbook")
    if user_prompt:
        run_query(user_prompt)
        st.rerun()
