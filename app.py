import streamlit as st
from rag_pipeline import load_qa_chain, ask

st.set_page_config(
    page_title="Document Analyst",
    page_icon="📄",
    layout="wide"
)

st.title("Document Analyst — RAG Chatbot")
st.caption("Ask any question about your document — powered by RAG + LLaMA 3 + Groq")

with st.sidebar:
    st.header("About this app")
    st.write("This app uses Retrieval-Augmented Generation (RAG) to answer "
             "questions about any document you load into it.")
    st.divider()
    st.write("**Try asking:**")
    sample_qs = [
        "What was the total revenue?",
        "What are the main risk factors?",
        "What are the key business segments?",
        "What is the R&D spending?",
        "What are the future growth plans?",
    ]
    for q in sample_qs:
        if st.button(q, use_container_width=True):
            st.session_state.pending_question = q

if "chain" not in st.session_state:
    with st.spinner("Loading document knowledge base..."):
        st.session_state.chain = load_qa_chain()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("sources"):
            st.caption(f"Sources: {', '.join(msg['sources'])}")

question = st.chat_input("Ask anything about your document...")

if hasattr(st.session_state, "pending_question"):
    question = st.session_state.pending_question
    del st.session_state.pending_question

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the document..."):
            result = ask(st.session_state.chain, question)
        st.write(result["answer"])
        st.caption(f"Sources: {', '.join(result['sources'])}")
        st.session_state.messages.append({
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"]
        })