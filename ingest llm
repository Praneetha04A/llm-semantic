"""
Document Ingestion Module

Supported formats:
- PDF
- DOCX
- TXT
- Markdown

Responsibilities:
1. Extract document text.
2. Clean extracted content.
3. Divide text into chunks.
4. Attach source metadata.
5. Prepare documents for embedding.
"""

import io
import re

from pypdf import PdfReader
from docx import Document


class DocumentIngestion:

    def __init__(
        self,
        chunk_size=800,
        chunk_overlap=150
    ):

        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive.")

        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError(
                "Overlap must be non-negative and smaller than chunk size."
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def clean_text(self, text):

        text = text.replace("\x00", " ")

        text = re.sub(
            r"[ \t]+",
            " ",
            text
        )

        text = re.sub(
            r"\n{3,}",
            "\n\n",
            text
        )

        return text.strip()

    def extract_pdf(self, file_bytes):

        reader = PdfReader(io.BytesIO(file_bytes))

        pages = []

        for page_number, page in enumerate(reader.pages, start=1):

            text = page.extract_text() or ""

            if text.strip():
                pages.append(
                    f"\n[Page {page_number}]\n{text}"
                )

        return "\n".join(pages)

    def extract_docx(self, file_bytes):

        document = Document(
            io.BytesIO(file_bytes)
        )

        paragraphs = [
            paragraph.text
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]

        return "\n".join(paragraphs)

    def extract_text(self, file_bytes, filename):

        extension = filename.lower().split(".")[-1]

        if extension == "pdf":
            text = self.extract_pdf(file_bytes)

        elif extension == "docx":
            text = self.extract_docx(file_bytes)

        elif extension in ["txt", "md"]:
            text = file_bytes.decode(
                "utf-8-sig",
                errors="replace"
            )

        else:
            raise ValueError(
                f"Unsupported document format: {extension}"
            )

        return self.clean_text(text)

    def split_text(self, text):

        text = self.clean_text(text)

        chunks = []

        start = 0

        while start < len(text):

            end = min(
                start + self.chunk_size,
                len(text)
            )

            if end < len(text):

                boundary = text.rfind(
                    " ",
                    start,
                    end
                )

                if boundary > start:
                    end = boundary

            chunk = text[start:end].strip()

            if chunk:
                chunks.append(chunk)

            if end >= len(text):
                break

            start = end - self.chunk_overlap

        return chunks

    def process_file(self, uploaded_file):

        filename = uploaded_file.name

        file_bytes = uploaded_file.getvalue()

        text = self.extract_text(
            file_bytes,
            filename
        )

        if not text:
            return []

        chunks = self.split_text(text)

        documents = []

        for index, chunk in enumerate(chunks):

            documents.append({
                "content": chunk,
                "metadata": {
                    "source": filename,
                    "chunk_id": index
                }
            })

        return documents


def process_documents(uploaded_files):

    ingestion = DocumentIngestion()

    all_documents = []

    for uploaded_file in uploaded_files:

        try:

            documents = ingestion.process_file(
                uploaded_file
            )

            all_documents.extend(documents)

        except Exception as error:

            print(
                f"Error processing {uploaded_file.name}: {error}"
            )

    return all_documents


if __name__ == "__main__":

    print("Document ingestion module loaded successfully.")
