"""
RAG Document Chatbot — Streamlit entry point.
"""

import os

import streamlit as st
from dotenv import load_dotenv

from vectorstore import load_and_chunk_pdfs, create_vectorstore, get_retriever
from rag_chain import build_rag_chain, format_sources

load_dotenv()

# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Document Chatbot",
    page_icon="📚",
    layout="wide",
)

# ── Session state initialisation ──────────────────────────────────────────────
defaults = {
    "messages": [],          # [{role, content, sources?}]
    "chat_history": [],      # [(question, answer)] for ConversationalRetrievalChain
    "vectorstore": None,
    "chain": None,
    "doc_info": [],          # [(filename, page_count)]
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ── Helper: count PDF pages without re-loading via LangChain ─────────────────
def _count_pages(uploaded_file) -> int:
    """Return the number of pages in a Streamlit UploadedFile PDF."""
    try:
        from pypdf import PdfReader
        uploaded_file.seek(0)
        reader = PdfReader(uploaded_file)
        return len(reader.pages)
    except Exception:
        return 0


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📚 RAG Document Chatbot")
    st.caption("Chat with your PDF documents using AI")

    st.divider()

    # Groq API key
    groq_api_key = st.text_input(
        "🔑 Groq API Key",
        type="password",
        value=os.getenv("GROQ_API_KEY", ""),
        placeholder="gsk_...",
        help="Free key at console.groq.com → No credit card required",
    )

    st.divider()

    # File uploader
    uploaded_files = st.file_uploader(
        "📄 Upload PDF Documents",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can upload one or more PDFs at once.",
    )

    # Process button
    process_disabled = not uploaded_files
    if st.button("⚡ Process Documents", type="primary", disabled=process_disabled):
        if not groq_api_key:
            st.error("Please enter your Groq API key before processing.")
        else:
            with st.spinner("Embedding documents — this may take ~30 s on first run…"):
                try:
                    docs = load_and_chunk_pdfs(uploaded_files)
                    vectorstore = create_vectorstore(docs)
                    retriever = get_retriever(vectorstore, k=4)
                    chain = build_rag_chain(retriever, groq_api_key)

                    # Persist in session state
                    st.session_state.vectorstore = vectorstore
                    st.session_state.chain = chain
                    st.session_state.messages = []
                    st.session_state.chat_history = []
                    st.session_state.doc_info = [
                        (f.name, _count_pages(f)) for f in uploaded_files
                    ]

                    st.success(
                        f"✅ Processed **{len(docs)}** chunks from "
                        f"**{len(uploaded_files)}** document(s)."
                    )
                except Exception as exc:
                    st.error(f"Processing failed: {exc}")

    # Show loaded document list
    if st.session_state.doc_info:
        st.divider()
        st.subheader("📂 Loaded Documents")
        for fname, pages in st.session_state.doc_info:
            st.markdown(f"- **{fname}** ({pages} page{'s' if pages != 1 else ''})")

    st.divider()

    # Clear conversation
    if st.button("🗑️ Clear Conversation"):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()

    st.divider()
    st.caption(
        "Built with LangChain · FAISS · Groq · Streamlit\n\n"
        "Day 4 of the 7-Day AI Portfolio Sprint"
    )


# ── Main chat area ────────────────────────────────────────────────────────────
st.title("💬 RAG Document Chatbot")
st.caption("Ask anything about your uploaded documents. Answers are grounded in the text.")

if st.session_state.vectorstore is None:
    st.info(
        "📥 **Upload PDF documents in the sidebar to start chatting with them.**\n\n"
        "Once processed, type your question below and the AI will answer using "
        "only the content of your documents — with exact source citations."
    )
else:
    # Render full conversation history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander("📎 View Sources"):
                    st.markdown(msg["sources"])

    # Chat input
    user_input = st.chat_input("Ask a question about your documents…")
    if user_input:
        # Show user message immediately
        with st.chat_message("user"):
            st.markdown(user_input)
        st.session_state.messages.append({"role": "user", "content": user_input})

        # Generate assistant response
        with st.chat_message("assistant"):
            with st.spinner("🔍 Searching documents and generating answer…"):
                try:
                    result = st.session_state.chain(
                        {
                            "question": user_input,
                            "chat_history": st.session_state.chat_history,
                        }
                    )
                    answer = result.get("answer", "No answer returned.")
                    source_docs = result.get("source_documents", [])
                    sources = format_sources(source_docs)

                    st.markdown(answer)
                    if source_docs:
                        with st.expander("📎 View Sources"):
                            st.markdown(sources)

                    # Update persistent history
                    st.session_state.chat_history.append((user_input, answer))
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                        }
                    )

                except Exception as exc:
                    error_text = str(exc)
                    if "api_key" in error_text.lower() or "401" in error_text:
                        st.error(
                            "❌ Invalid Groq API key. Please check your key and re-process the documents."
                        )
                    else:
                        st.error(f"❌ An error occurred: {error_text}")
