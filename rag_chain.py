"""
LangChain RAG pipeline: chain construction and source formatting.
"""

from typing import List

from langchain_groq import ChatGroq
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate
from langchain.schema import Document


_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer questions strictly based on the "
    "provided context. If the answer is not in the context, say "
    "'I cannot find this information in the uploaded documents.' "
    "Do not make up answers."
)

_QA_PROMPT_TEMPLATE = (
    _SYSTEM_PROMPT
    + """

Context:
{context}

Question: {question}
Helpful Answer:"""
)

_QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=_QA_PROMPT_TEMPLATE,
)


def build_rag_chain(retriever, groq_api_key: str) -> ConversationalRetrievalChain:  # noqa: E501
    """
    Build a ConversationalRetrievalChain backed by Groq's llama3-8b-8192.

    Args:
        retriever: LangChain retriever from a FAISS vector store.
        groq_api_key: Groq API key string.

    Returns:
        Configured ConversationalRetrievalChain ready to accept
        {"question": ..., "chat_history": [...]} inputs.
    """
    llm = ChatGroq(
        groq_api_key=groq_api_key,
        model_name="llama-3.1-8b-instant",
        temperature=0,
        max_tokens=1024,
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": _QA_PROMPT},
        verbose=False,
    )
    return chain


def format_sources(source_docs: List[Document]) -> str:
    """
    Format retrieved source documents into a deduplicated citation string.

    Args:
        source_docs: List of LangChain Document objects returned by the chain.

    Returns:
        A formatted string of unique citations, one per line.
        Example:
            Source: [ai_overview.pdf], Page 1
            Source: [ml_concepts.pdf], Page 2
    """
    seen: set = set()
    lines: List[str] = []

    for doc in source_docs:
        source = doc.metadata.get("source", "Unknown")
        # PyPDFLoader uses 0-based page numbers
        raw_page = doc.metadata.get("page", 0)
        page = int(raw_page) + 1
        key = f"{source}::{page}"

        if key not in seen:
            seen.add(key)
            lines.append(f"**Source:** [{source}], Page {page}")

    return "\n".join(lines) if lines else "No sources available."
