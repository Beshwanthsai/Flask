# python
import os
from pathlib import Path
from typing import List, Tuple, Dict, Any
import math
from collections import Counter
import re
import json
from datetime import datetime


_WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)


def _tokenize(text: str) -> List[str]:
    return _WORD_RE.findall(text.lower())


def compute_tfidf(docs: List[str]) -> Tuple[List[str], List[List[float]]]:
    docs = [d for d in (doc.strip() for doc in docs) if d]
    if not docs:
        return [], []

    tokenized_docs = [_tokenize(doc) for doc in docs]
    all_terms = sorted({t for doc in tokenized_docs for t in doc})
    num_docs = len(tokenized_docs)

    df = {term: sum(1 for doc in tokenized_docs if term in doc) for term in all_terms}
    idf = {term: math.log((1 + num_docs) / (1 + df_val)) + 1.0 for term, df_val in df.items()}

    matrix: List[List[float]] = []
    for tokens in tokenized_docs:
        counts = Counter(tokens)
        row = [counts.get(term, 0) * idf[term] for term in all_terms]
        norm = math.sqrt(sum(v * v for v in row))
        if norm > 0.0:
            row = [v / norm for v in row]
        matrix.append([float(v) for v in row])

    return all_terms, matrix


def _make_json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_make_json_safe(v) for v in obj]
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    return str(obj)


def _save_json_to_outputs(result: Dict[str, Any], prefix: str = "skill3_tfidf") -> str:
    # Determine project root (two levels up from this file: Project/service -> Project)
    project_root = Path(__file__).resolve().parents[1]
    outputs_dir = project_root / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    filename = f"{prefix}_{timestamp}.json"
    path = outputs_dir / filename

    # Ensure JSON serializable
    try:
        with path.open("w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
    except (TypeError, ValueError):
        safe = _make_json_safe(result)
        with path.open("w", encoding="utf-8") as f:
            json.dump(safe, f, ensure_ascii=False, indent=2)

    return str(path)


def compute_tfidf_from_text(text: str, save_file: bool = True) -> Dict[str, Any]:
    """
    Processes textarea text (one document per line), returns TF-IDF data and optionally saves JSON file.
    Returned dict keys:
      - 'terms': vocabulary list
      - 'matrix': full TF-IDF matrix (list of vectors)
      - 'documents': list of {index, text, scores, vector}
      - 'json': pretty JSON string
      - 'json_path': file path where JSON was saved (present if save_file=True)
    """
    docs = [line for line in (l.strip() for l in text.splitlines()) if line]
    terms, matrix = compute_tfidf(docs)

    documents = []
    for i, row in enumerate(matrix):
        scores = {term: float(score) for term, score in zip(terms, row) if score > 0.0}
        documents.append({
            "index": i,
            "text": docs[i],
            "scores": scores,
            "vector": [float(v) for v in row],
        })

    result = {
        "terms": terms,
        "matrix": matrix,
        "documents": documents,
    }

    # Attach pretty JSON string
    try:
        result_json = json.dumps(result, ensure_ascii=False, indent=2)
    except (TypeError, ValueError):
        result_json = json.dumps(_make_json_safe(result), ensure_ascii=False, indent=2)
    result["json"] = result_json

    # Save to file and include path
    if save_file:
        result["json_path"] = _save_json_to_outputs(result)

    return result
