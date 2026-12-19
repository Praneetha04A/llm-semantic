"""
RAG-Based LLM Semantic Search System
BS-VF-2026

Main Streamlit Application

Features:
- Document uploading
- Document ingestion
- Semantic vector search
- Context retrieval
- LLM-based question answering
- Source document references
"""

import streamlit as st

from ingest_llm import process_documents
from vector_store_llm import VectorStore
from rag_pipeline_llm import RAGPipeline


st.set_page_config(
    page_title="LLM Semantic Search",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 RAG-Based Semantic Search")
st.caption(
    "Retrieval-Augmented Generation using LLMs and Vector Search"
)

st.sidebar.header("System Configuration")

model_name = st.sidebar.text_input(
    "Ollama Model",
    value="llama3.2"
)

top_k = st.sidebar.slider(
    "Number of Retrieved Chunks",
    min_value=1,
    max_value=10,
    value=4
)

st.sidebar.info(
    "Upload documents, index their content, "
    "and ask questions using semantic search."
)

# Initialize session state

if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorStore()

if "document_count" not in st.session_state:
    st.session_state.document_count = 0

if "rag_pipeline" not in st.session_state:
    st.session_state.rag_pipeline = None


# =====================================
# DOCUMENT UPLOAD
# =====================================

st.header("1. Upload Documents")

uploaded_files = st.file_uploader(
    "Upload PDF, DOCX, TXT or Markdown files",
    type=["pdf", "docx", "txt", "md"],
    accept_multiple_files=True
)

if st.button("Process and Index Documents"):

    if not uploaded_files:
        st.warning("Please upload documents first.")

    else:
        with st.spinner("Processing documents..."):

            documents = process_documents(uploaded_files)

            if documents:

                vector_store = st.session_state.vector_store

                vector_store.add_documents(documents)

                vector_store.save()

                st.session_state.document_count += len(documents)

                st.session_state.rag_pipeline = RAGPipeline(
                    vector_store=vector_store,
                    model_name=model_name,
                    top_k=top_k
                )

                st.success(
                    f"Successfully indexed {len(documents)} document chunks."
                )

            else:
                st.error("No readable content was found.")


# =====================================
# SYSTEM INFORMATION
# =====================================

st.header("2. Knowledge Base")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Indexed Chunks",
        st.session_state.vector_store.count
    )

with col2:
    st.metric(
        "Uploaded Documents",
        st.session_state.document_count
    )


# =====================================
# QUESTION ANSWERING
# =====================================

st.header("3. Ask Questions")

question = st.text_area(
    "Enter your question",
    placeholder="Ask something about your uploaded documents..."
)

if st.button("Generate Answer"):

    if not question.strip():
        st.warning("Please enter a question.")

    elif st.session_state.vector_store.count == 0:
        st.warning("Please index documents first.")

    else:

        with st.spinner("Searching and generating answer..."):

            pipeline = RAGPipeline(
                vector_store=st.session_state.vector_store,
                model_name=model_name,
                top_k=top_k
            )

            try:
                result = pipeline.answer(question)

                st.subheader("Generated Answer")

                st.write(result["answer"])

                st.subheader("Retrieved Sources")

                for source in result["sources"]:

                    with st.expander(
                        source["source"]
                    ):

                        st.write(source["content"])

                        st.caption(
                            f"Similarity score: "
                            f"{source['score']:.4f}"
                        )

            except Exception as error:

                st.error(
                    f"Unable to generate answer: {error}"
                )


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "RAG System | LLM | Semantic Search | FAISS | "
    "Sentence Transformers"
)
