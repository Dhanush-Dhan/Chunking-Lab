import time
from typing import List, Tuple, Dict
import google.generativeai as genai
from anthropic import Anthropic
from pinecone import Pinecone


class RAGPipeline:
    """RAG pipeline with Pinecone and Gemini."""

    def __init__(self,
                 pinecone_api_key: str,
                 pinecone_index: str,
                 gemini_api_key: str,
                 claude_api_key: str,
                 embedding_model: str = "models/embedding-001",
                 chat_model: str = "claude-haiku-5-5-20251001",
                 k: int = 3):

        self.embedding_model = embedding_model
        self.chat_model = chat_model
        self.k = k
        self.pinecone_index = pinecone_index

        genai.configure(api_key=gemini_api_key)
        self.claude_client = Anthropic(api_key=claude_api_key)

        try:
            self.pc = Pinecone(api_key=pinecone_api_key)
            self.index = self.pc.Index(pinecone_index)
        except Exception as e:
            print(f"Pinecone connection error: {e}")
            self.index = None

        self.embedding_calls = 0
        self.llm_calls = 0
        self.answer_prompt = """You are answering questions about a single document. Use ONLY the context below. If the context does not contain the answer, say "Not found in the retrieved context." Quote numbers exactly as written.

Context:
{retrieved_chunks}

Question: {question}

Answer:"""

    def create_collection(self, collection_name: str, chunks: List[str], metadata: Dict) -> Tuple[int, int]:
        """Create a collection and index chunks."""
        if not self.index:
            return 0, 0

        embeddings_calls = 0
        indexed_count = 0

        try:
            vectors = []
            batch_size = 10

            for i in range(0, len(chunks), batch_size):
                batch = chunks[i:i + batch_size]

                embeddings = genai.embed_content(
                    model=self.embedding_model,
                    content=batch,
                    task_type="retrieval_document"
                )["embedding"]

                embeddings_calls += 1

                for j, (chunk, embedding) in enumerate(zip(batch, embeddings)):
                    vector_id = f"{collection_name}_{i + j}"
                    vectors.append({
                        "id": vector_id,
                        "values": embedding,
                        "metadata": {
                            "text": chunk[:1000],
                            "collection": collection_name,
                            "chunk_index": i + j
                        }
                    })

            if vectors:
                self.index.upsert(vectors=vectors, namespace=collection_name)
                indexed_count = len(vectors)

        except Exception as e:
            print(f"Error creating collection: {e}")

        return embeddings_calls, indexed_count

    def retrieve_chunks(self, question: str, collection_name: str) -> Tuple[List[Tuple[str, float]], int]:
        """Retrieve top-k chunks for a question."""
        if not self.index:
            return [], 0

        try:
            query_embedding = genai.embed_content(
                model=self.embedding_model,
                content=[question],
                task_type="retrieval_query"
            )["embedding"][0]

            embedding_calls = 1

            results = self.index.query(
                vector=query_embedding,
                top_k=self.k,
                namespace=collection_name,
                include_metadata=True
            )

            retrieved = []
            for match in results["matches"]:
                text = match["metadata"].get("text", "")
                score = match["score"]
                retrieved.append((text, score))

            return retrieved, embedding_calls

        except Exception as e:
            print(f"Error retrieving chunks: {e}")
            return [], 0

    def generate_answer(self, question: str, chunks: List[Tuple[str, float]]) -> Tuple[str, int]:
        """Generate answer using retrieved chunks."""
        chunk_texts = [c[0] for c in chunks]
        context = "\n\n".join(chunk_texts)

        prompt = self.answer_prompt.format(
            retrieved_chunks=context,
            question=question
        )

        try:
            response = self.claude_client.messages.create(
                model=self.chat_model,
                max_tokens=1024,
                temperature=0,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            answer = response.content[0].text

            return answer, 1  # 1 LLM call

        except Exception as e:
            print(f"Error generating answer: {e}")
            return "Error generating answer", 0

    def rag_query(self, question: str, collection_name: str) -> Dict:
        """Full RAG pipeline: retrieve and generate."""
        retrieved, embed_calls = self.retrieve_chunks(question, collection_name)

        if not retrieved:
            return {
                "answer": "No relevant chunks found.",
                "chunks": [],
                "scores": [],
                "embedding_calls": embed_calls,
                "llm_calls": 0
            }

        answer, llm_calls = self.generate_answer(question, retrieved)

        return {
            "answer": answer,
            "chunks": [c[0] for c in retrieved],
            "scores": [c[1] for c in retrieved],
            "embedding_calls": embed_calls,
            "llm_calls": llm_calls
        }


class InMemoryVectorStore:
    """In-memory vector store fallback when Pinecone is unavailable."""

    def __init__(self):
        self.collections = {}

    def create_collection(self, name: str, chunks: List[str], metadata: Dict):
        """Create collection with chunks."""
        try:
            embeddings = []
            for i in range(0, len(chunks), 5):
                batch = chunks[i:i + 5]
                batch_embeddings = genai.embed_content(
                    model="models/embedding-001",
                    content=batch,
                    task_type="retrieval_document"
                )["embedding"]
                embeddings.extend(batch_embeddings)

            self.collections[name] = {
                "chunks": chunks,
                "embeddings": embeddings,
                "metadata": metadata
            }
            return 1, len(chunks)
        except Exception as e:
            print(f"Error: {e}")
            return 0, 0

    def retrieve(self, question: str, collection_name: str, k: int = 3) -> List[Tuple[str, float]]:
        """Retrieve top-k chunks."""
        if collection_name not in self.collections:
            return []

        try:
            query_embedding = genai.embed_content(
                model="models/embedding-001",
                content=[question],
                task_type="retrieval_query"
            )["embedding"][0]

            collection = self.collections[collection_name]
            chunks = collection["chunks"]
            embeddings = collection["embeddings"]

            similarities = []
            for i, embedding in enumerate(embeddings):
                sim = self._cosine_similarity(query_embedding, embedding)
                similarities.append((i, sim))

            top_k = sorted(similarities, key=lambda x: x[1], reverse=True)[:k]

            return [(chunks[i], score) for i, score in top_k]
        except Exception as e:
            print(f"Error: {e}")
            return []

    def _cosine_similarity(self, a, b) -> float:
        import numpy as np
        a, b = np.array(a), np.array(b)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
