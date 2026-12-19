"""
FAISS Vector Store Module

Responsibilities:

1. Store document embeddings.
2. Maintain document metadata.
3. Perform semantic similarity search.
4. Retrieve top-k relevant documents.
5. Persist vector indexes locally.

Vector Database:
FAISS

Similarity:
Cosine similarity using normalized vectors
and inner product search.
"""

import os
import json

import faiss
import numpy as np

from embeddings_llm import EmbeddingGenerator


class VectorStore:

    def __init__(
        self,
        storage_path="vector_db",
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ):

        self.storage_path = storage_path

        self.index_path = os.path.join(
            storage_path,
            "document_index.faiss"
        )

        self.metadata_path = os.path.join(
            storage_path,
            "document_metadata.json"
        )

        self.embedding_generator = EmbeddingGenerator(
            model_name
        )

        self.index = None
        self.documents = []

        self.dimension = None

        os.makedirs(
            self.storage_path,
            exist_ok=True
        )

        self.load()

    @property
    def count(self):

        if self.index is None:
            return 0

        return self.index.ntotal

    def create_index(self, dimension):

        self.dimension = dimension

        self.index = faiss.IndexFlatIP(
            dimension
        )

    def add_documents(self, documents):

        if not documents:
            return

        texts = [
            document["content"]
            for document in documents
        ]

        embeddings = (
            self.embedding_generator.generate_embeddings(
                texts
            )
        )

        if self.index is None:

            self.create_index(
                embeddings.shape[1]
            )

        elif embeddings.shape[1] != self.dimension:

            raise ValueError(
                "Embedding dimensions do not match the existing index."
            )

        self.index.add(
            np.ascontiguousarray(
                embeddings,
                dtype=np.float32
            )
        )

        self.documents.extend(
            documents
        )

    def search(self, query, top_k=4):

        if self.index is None or self.count == 0:
            return []

        if top_k <= 0:
            return []

        query_embedding = (
            self.embedding_generator.generate_embedding(
                query
            )
        )

        query_embedding = np.asarray(
            [query_embedding],
            dtype=np.float32
        )

        scores, indices = self.index.search(
            query_embedding,
            min(top_k, self.count)
        )

        results = []

        for score, index in zip(
            scores[0],
            indices[0]
        ):

            if index < 0:
                continue

            document = self.documents[index]

            results.append({
                "content": document["content"],
                "metadata": document["metadata"],
                "score": float(score)
            })

        return results

    def save(self):

        if self.index is None:
            return

        faiss.write_index(
            self.index,
            self.index_path
        )

        with open(
            self.metadata_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.documents,
                file,
                ensure_ascii=False,
                indent=4
            )

        print("Vector database saved successfully.")

    def load(self):

        if not (
            os.path.exists(self.index_path)
            and os.path.exists(self.metadata_path)
        ):
            return

        index = faiss.read_index(
            self.index_path
        )

        with open(
            self.metadata_path,
            "r",
            encoding="utf-8"
        ) as file:

            documents = json.load(file)

        if index.ntotal != len(documents):
            raise ValueError(
                "Vector index and metadata counts do not match."
            )

        if index.d != self.embedding_generator.model.get_sentence_embedding_dimension():
            raise ValueError(
                "Saved index embedding dimension does not match the model."
            )

        self.index = index
        self.dimension = index.d
        self.documents = documents

        print(
            f"Loaded {self.count} document vectors."
        )

    def clear(self):

        self.index = None
        self.documents = []
        self.dimension = None

        for path in [
            self.index_path,
            self.metadata_path
        ]:

            if os.path.exists(path):
                os.remove(path)

        print("Vector database cleared.")


if __name__ == "__main__":

    store = VectorStore()

    sample_documents = [
        {
            "content": "Machine learning enables systems to learn from data.",
            "metadata": {
                "source": "sample.txt",
                "chunk_id": 0
            }
        },
        {
            "content": "Vector databases support semantic similarity search.",
            "metadata": {
                "source": "sample.txt",
                "chunk_id": 1
            }
        }
    ]

    store.add_documents(
        sample_documents
    )

    results = store.search(
        "How does semantic search work?",
        top_k=2
    )

    for result in results:
        print(result)

    store.save()
