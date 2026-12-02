"""
Embedding Generation Module

Purpose:
Convert text into numerical vector representations
using Sentence Transformer models.

Model:
all-MiniLM-L6-v2

Applications:
- Semantic similarity
- Document retrieval
- Question embedding
"""

import numpy as np

from sentence_transformers import SentenceTransformer


class EmbeddingGenerator:

    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ):

        self.model_name = model_name

        self.model = SentenceTransformer(
            model_name
        )

    def generate_embedding(self, text):

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text cannot be empty.")

        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return embedding.astype("float32")

    def generate_embeddings(self, texts):

        if not texts:
            return np.empty((0, 384), dtype="float32")

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        return embeddings.astype("float32")

    def calculate_similarity(self, text1, text2):

        vector1 = self.generate_embedding(text1)
        vector2 = self.generate_embedding(text2)

        similarity = np.dot(vector1, vector2)

        return float(similarity)


if __name__ == "__main__":

    generator = EmbeddingGenerator()

    text1 = "Artificial intelligence and machine learning"
    text2 = "Deep learning and intelligent systems"

    similarity = generator.calculate_similarity(
        text1,
        text2
    )

    print("Semantic Similarity:", similarity)
