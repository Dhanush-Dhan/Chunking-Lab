import re
import json
import time
from typing import List, Dict, Tuple
from abc import ABC, abstractmethod
import google.generativeai as genai
from anthropic import Anthropic


class ChunkingStrategy(ABC):
    """Base class for all chunking strategies."""

    def __init__(self, name: str):
        self.name = name
        self.chunks = []
        self.metadata = {"strategy": name, "time_ms": 0, "api_calls": 0}

    @abstractmethod
    def chunk(self, text: str, structured_data: Dict = None) -> Tuple[List[str], Dict]:
        """Chunk text and return chunks with metadata."""
        pass


class FixedSizeChunking(ChunkingStrategy):
    """Fixed-size chunking with overlap."""

    def __init__(self, chunk_size: int = 400, overlap: int = 50):
        super().__init__("Fixed-Size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str, structured_data: Dict = None) -> Tuple[List[str], Dict]:
        start = time.time()
        chunks = []
        step = self.chunk_size - self.overlap

        for i in range(0, len(text), step):
            chunk = text[i:i + self.chunk_size]
            if chunk.strip():
                chunks.append(chunk)

        self.chunks = chunks
        self.metadata["time_ms"] = (time.time() - start) * 1000
        self.metadata["api_calls"] = 0

        return chunks, self.metadata


class RecursiveChunking(ChunkingStrategy):
    """Recursive chunking that respects document structure."""

    def __init__(self, chunk_size: int = 400):
        super().__init__("Recursive")
        self.chunk_size = chunk_size
        self.separators = ["\n\n", "\n", ". ", " "]

    def chunk(self, text: str, structured_data: Dict = None) -> Tuple[List[str], Dict]:
        start = time.time()
        chunks = self._recursive_split(text, self.separators, 0)
        chunks = [c for c in chunks if c.strip()]

        self.chunks = chunks
        self.metadata["time_ms"] = (time.time() - start) * 1000
        self.metadata["api_calls"] = 0

        return chunks, self.metadata

    def _recursive_split(self, text: str, separators: List[str], depth: int) -> List[str]:
        if len(text) < self.chunk_size:
            return [text]

        if depth >= len(separators):
            return [text[i:i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]

        separator = separators[depth]
        splits = text.split(separator)

        chunks = []
        current_chunk = ""

        for split in splits:
            if len(current_chunk) + len(split) + len(separator) < self.chunk_size:
                current_chunk += split + separator
            else:
                if current_chunk:
                    chunks.append(current_chunk.rstrip(separator))
                if len(split) > self.chunk_size:
                    chunks.extend(self._recursive_split(split, separators, depth + 1))
                else:
                    current_chunk = split + separator

        if current_chunk:
            chunks.append(current_chunk.rstrip(separator))

        return chunks


class SemanticChunking(ChunkingStrategy):
    """Semantic chunking using sentence embeddings."""

    def __init__(self, embedding_model: str = "models/embedding-001", threshold: float = 0.5):
        super().__init__("Semantic")
        self.embedding_model = embedding_model
        self.threshold = threshold

    def chunk(self, text: str, structured_data: Dict = None) -> Tuple[List[str], Dict]:
        start = time.time()

        sentences = re.split(r'(?<=[.!?])\s+', text)
        sentences = [s.strip() for s in sentences if s.strip()]

        if not sentences:
            return [text], self.metadata

        try:
            embeddings = genai.embed_content(
                model=self.embedding_model,
                content=sentences,
                task_type="retrieval_document"
            )["embedding"]

            self.metadata["api_calls"] = 1

            chunks = self._merge_sentences(sentences, embeddings)
        except Exception as e:
            print(f"Semantic chunking fallback: {e}")
            chunks = self._merge_sentences(sentences, None)

        self.chunks = chunks
        self.metadata["time_ms"] = (time.time() - start) * 1000

        return chunks, self.metadata

    def _merge_sentences(self, sentences: List[str], embeddings: List = None) -> List[str]:
        if not embeddings:
            chunk = ""
            chunks = []
            for s in sentences:
                if len(chunk) + len(s) < 400:
                    chunk += " " + s if chunk else s
                else:
                    if chunk:
                        chunks.append(chunk)
                    chunk = s
            if chunk:
                chunks.append(chunk)
            return chunks

        chunks = []
        current_chunk = [0]

        for i in range(1, len(embeddings)):
            similarity = self._cosine_similarity(embeddings[i-1], embeddings[i])

            if similarity < self.threshold:
                chunk_text = " ".join(sentences[j] for j in current_chunk)
                if len(chunk_text) > 50:
                    chunks.append(chunk_text)
                current_chunk = [i]
            else:
                current_chunk.append(i)

        if current_chunk:
            chunk_text = " ".join(sentences[j] for j in current_chunk)
            if len(chunk_text) > 50:
                chunks.append(chunk_text)

        return chunks

    def _cosine_similarity(self, a, b) -> float:
        import numpy as np
        a, b = np.array(a), np.array(b)
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)


class LLMChunking(ChunkingStrategy):
    """LLM-based intelligent chunking using Claude."""

    def __init__(self, model: str = "claude-haiku-5-5-20251001", claude_api_key: str = None):
        super().__init__("LLM-Based")
        self.model = model
        self.claude_client = Anthropic(api_key=claude_api_key) if claude_api_key else None

    def chunk(self, text: str, structured_data: Dict = None) -> Tuple[List[str], Dict]:
        start = time.time()

        prompt = """Split the document below into chunks for a retrieval system. Rules:
1. Each chunk must be self-contained: replace pronouns and vague references with specific names.
2. Keep each chunk to a single idea, 300-600 characters.
3. Keep section headings or dates with the text they apply to.
4. Remove repeated boilerplate such as signatures and disclaimers.
5. If a later statement updates an earlier one, write a chunk noting what it replaced.
6. Do not invent facts. Copy numbers exactly.
Return a JSON array of strings and nothing else.

Document:
{document_text}"""

        try:
            if not self.claude_client:
                raise ValueError("Claude API key not provided")

            response = self.claude_client.messages.create(
                model=self.model,
                max_tokens=4096,
                temperature=0,
                messages=[
                    {"role": "user", "content": prompt.format(document_text=text[:8000])}
                ]
            )

            self.metadata["api_calls"] = 1

            json_text = response.content[0].text.strip()
            if "```json" in json_text:
                json_text = json_text.split("```json")[1].split("```")[0]
            elif "```" in json_text:
                json_text = json_text.split("```")[1].split("```")[0]

            chunks = json.loads(json_text)
            chunks = [str(c).strip() for c in chunks if c and len(str(c).strip()) > 20]
        except Exception as e:
            print(f"LLM chunking error: {e}")
            chunks = text.split(". ")
            chunks = [c.strip() + "." for c in chunks if c.strip()]

        self.chunks = chunks
        self.metadata["time_ms"] = (time.time() - start) * 1000

        return chunks, self.metadata


class StructureBasedChunking(ChunkingStrategy):
    """Structure-aware chunking using heading information."""

    def __init__(self):
        super().__init__("Structure-Based")

    def chunk(self, text: str, structured_data: Dict = None) -> Tuple[List[str], Dict]:
        start = time.time()

        chunks = []

        if structured_data and "structure" in structured_data:
            chunks = self._chunk_with_structure(text, structured_data["structure"])
        else:
            chunks = self._chunk_without_structure(text)

        self.chunks = chunks
        self.metadata["time_ms"] = (time.time() - start) * 1000
        self.metadata["api_calls"] = 0

        return chunks, self.metadata

    def _chunk_with_structure(self, text: str, structure: Dict) -> List[str]:
        chunks = []

        for section in structure.get("sections", []):
            heading = section.get("heading", "")
            heading_level = section.get("level", 0)
            content = section.get("text", "")

            if len(content) < 300:
                chunk = f"# {heading}\n{content}" if heading else content
                chunks.append(chunk.strip())
            else:
                sub_chunks = content.split(". ")
                current = f"# {heading}\n" if heading else ""

                for sub in sub_chunks:
                    if len(current) + len(sub) < 400:
                        current += sub + ". "
                    else:
                        if current.strip():
                            chunks.append(current.strip())
                        current = sub + ". "

                if current.strip():
                    chunks.append(current.strip())

        return chunks

    def _chunk_without_structure(self, text: str) -> List[str]:
        heading_pattern = r'^#{1,6}\s+.+$'
        lines = text.split('\n')

        chunks = []
        current_chunk = ""
        current_heading = ""

        for line in lines:
            if re.match(heading_pattern, line):
                if current_chunk.strip():
                    chunk_text = f"{current_heading}\n{current_chunk}" if current_heading else current_chunk
                    chunks.append(chunk_text.strip())
                current_heading = line
                current_chunk = ""
            else:
                current_chunk += line + "\n"

                if len(current_chunk) > 400:
                    chunk_text = f"{current_heading}\n{current_chunk}" if current_heading else current_chunk
                    chunks.append(chunk_text.strip())
                    current_chunk = ""

        if current_chunk.strip():
            chunk_text = f"{current_heading}\n{current_chunk}" if current_heading else current_chunk
            chunks.append(chunk_text.strip())

        return chunks
