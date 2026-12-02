"""
RAG Pipeline

Retrieval-Augmented Generation using:

- Sentence Transformers
- FAISS
- Ollama LLM

Workflow:

User Question
     |
     v
Query Embedding
     |
     v
Semantic Retrieval
     |
     v
Context Construction
     |
     v
LLM Prompt
     |
     v
Generated Response
"""

import os
import requests

from dotenv import load_dotenv

load_dotenv()


class RAGPipeline:

    def __init__(
        self,
        vector_store,
        model_name="llama3.2",
        top_k=4
    ):

        self.vector_store = vector_store
        self.model_name = model_name
        self.top_k = top_k

        self.ollama_url = os.getenv(
            "OLLAMA_URL",
            "http://localhost:11434"
        )

    def retrieve_context(self, question):

        results = self.vector_store.search(
            question,
            top_k=self.top_k
        )

        return results

    def build_prompt(self, question, retrieved_documents):

        if not retrieved_documents:
            return None

        context_parts = []

        for document in retrieved_documents:

            context_parts.append(
                f"Source: {document['metadata']['source']}\n"
                f"Content: {document['content']}"
            )

        context = "\n\n".join(context_parts)

        prompt = f"""
You are a document-based AI assistant.

Answer the user's question using ONLY the
information provided in the retrieved context.

Instructions:

1. Give accurate and clear answers.
2. Do not invent facts.
3. Do not assume information absent from context.
4. If the answer is not available, explicitly say so.
5. Keep the answer relevant to the question.
6. Distinguish facts from uncertainty.

RETRIEVED CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
"""

        return prompt

    def generate_response(self, prompt):

        response = requests.post(
            f"{self.ollama_url}/api/generate",
            json={
                "model": self.model_name,
                "prompt": prompt,
                "stream": False
            },
            timeout=180
        )

        response.raise_for_status()

        result = response.json()

        return result.get(
            "response",
            "No response generated."
        )

    def answer(self, question):

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        retrieved_documents = self.retrieve_context(
            question
        )

        if not retrieved_documents:
            return {
                "answer": (
                    "I could not find relevant information "
                    "in the indexed documents."
                ),
                "sources": []
            }

        prompt = self.build_prompt(
            question,
            retrieved_documents
        )

        answer = self.generate_response(prompt)

        sources = []

        for document in retrieved_documents:

            sources.append({
                "source": document["metadata"]["source"],
                "content": document["content"],
                "score": document["score"]
            })

        return {
            "answer": answer,
            "sources": sources
        }
