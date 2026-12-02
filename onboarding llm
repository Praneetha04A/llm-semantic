# Project Onboarding Guide

## Project Name
LLM-Based Retrieval-Augmented Generation and Semantic Search

## Step 1: Prerequisites

Install:

- Python 3.10 or later
- pip
- Git
- Ollama
- Visual Studio Code (recommended)

## Step 2: Create Virtual Environment

Windows:

python -m venv venv

venv\Scripts\activate

Linux/macOS:

python3 -m venv venv

source venv/bin/activate

## Step 3: Install Dependencies

pip install -r requirements_llm.txt

## Step 4: Download the LLM

Install Ollama from:

https://ollama.com/

Download a model:

ollama pull llama3.2

Start Ollama:

ollama serve

## Step 5: Run the Application

streamlit run app_llm.py

## Step 6: Upload Documents

Supported formats:

- PDF
- DOCX
- TXT
- Markdown

Upload the documents through the Streamlit interface.

## Step 7: Generate Embeddings

Click Process and Index Documents.

The application will:

1. Extract text.
2. Split the text into chunks.
3. Generate embeddings.
4. Store vectors in FAISS.

## Step 8: Ask Questions

Enter a question related to the uploaded documents.

The system will:

1. Convert the question into an embedding.
2. Search for similar document chunks.
3. Retrieve relevant context.
4. Send context and question to the LLM.
5. Generate an answer.

## Step 9: Troubleshooting

### Ollama connection error

Check whether Ollama is running:

ollama list

### Missing dependency

Run:

pip install -r requirements_llm.txt

### No search results

Upload and index documents before asking questions.

### Empty PDF extraction

The PDF may contain scanned images. OCR preprocessing
is required for image-only PDFs.

## Expected Result

A working document-based intelligent question-answering
system using semantic vector search and LLM generation.
