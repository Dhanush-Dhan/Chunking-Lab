import io
import json
from typing import List, Dict, Tuple
from pypdf import PdfReader


def extract_pdf_info(pdf_file) -> Tuple[str, int, int, bytes]:
    """Extract text, page count, character count, and raw bytes from PDF."""
    pdf_bytes = pdf_file.read()
    pdf_reader = PdfReader(io.BytesIO(pdf_bytes))

    page_count = len(pdf_reader.pages)
    text = ""

    for page in pdf_reader.pages:
        text += page.extract_text() + "\n"

    char_count = len(text)

    return text, page_count, char_count, pdf_bytes


def extract_pdf_structure(pdf_bytes: bytes) -> Dict:
    """Extract text with structure information (headings, etc.)."""
    pdf_reader = PdfReader(io.BytesIO(pdf_bytes))

    structure = {
        "sections": [],
        "total_pages": len(pdf_reader.pages)
    }

    for page_num, page in enumerate(pdf_reader.pages):
        text = page.extract_text()

        lines = text.split('\n')
        for line in lines:
            stripped = line.strip()
            if stripped and len(stripped) > 3:
                structure["sections"].append({
                    "page": page_num + 1,
                    "text": stripped,
                    "heading": "",
                    "level": 0
                })

    return structure


def calculate_chunk_stats(chunks: List[str]) -> Dict:
    """Calculate statistics about chunks."""
    if not chunks:
        return {
            "num_chunks": 0,
            "avg_length": 0,
            "max_length": 0,
            "min_length": 0
        }

    lengths = [len(c) for c in chunks]

    return {
        "num_chunks": len(chunks),
        "avg_length": int(sum(lengths) / len(lengths)),
        "max_length": max(lengths),
        "min_length": min(lengths),
        "total_chars": sum(lengths)
    }


def format_chunk_display(chunk: str, max_length: int = 200) -> str:
    """Format chunk for display, truncating if necessary."""
    if len(chunk) > max_length:
        return chunk[:max_length] + "..."
    return chunk


def save_results_to_csv(results: Dict, filename: str):
    """Save all questions, answers, and scores to CSV."""
    import csv

    with open(filename, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)

        writer.writerow([
            "Document", "Strategy", "Question",
            "Answer", "Retrieved_Chunk_1", "Score_1",
            "Retrieved_Chunk_2", "Score_2",
            "Retrieved_Chunk_3", "Score_3",
            "Evaluator_Score"
        ])

        for doc_name, doc_results in results.items():
            for strategy, strategy_results in doc_results.items():
                for q_idx, (question, answer_data) in enumerate(strategy_results.items()):
                    chunks = answer_data.get("chunks", [])
                    scores = answer_data.get("chunk_scores", [0, 0, 0])
                    eval_score = answer_data.get("eval_score", "")

                    writer.writerow([
                        doc_name,
                        strategy,
                        question,
                        answer_data.get("answer", ""),
                        chunks[0] if len(chunks) > 0 else "",
                        scores[0] if len(scores) > 0 else "",
                        chunks[1] if len(chunks) > 1 else "",
                        scores[1] if len(scores) > 1 else "",
                        chunks[2] if len(chunks) > 2 else "",
                        scores[2] if len(scores) > 2 else "",
                        eval_score
                    ])


def create_summary_matrix(results: Dict) -> Dict:
    """Create 5x5 summary matrix (documents x strategies)."""
    import numpy as np

    documents = list(results.keys())
    strategies = ["Fixed-Size", "Recursive", "Semantic", "LLM-Based", "Structure-Based"]

    matrix = np.zeros((len(documents), len(strategies)))

    for doc_idx, doc_name in enumerate(documents):
        for strat_idx, strategy in enumerate(strategies):
            if strategy in results[doc_name]:
                scores = []
                for question, answer_data in results[doc_name][strategy].items():
                    if "eval_score" in answer_data and answer_data["eval_score"]:
                        try:
                            scores.append(float(answer_data["eval_score"]))
                        except:
                            pass

                if scores:
                    matrix[doc_idx, strat_idx] = np.mean(scores)

    return {
        "documents": documents,
        "strategies": strategies,
        "matrix": matrix.tolist()
    }
