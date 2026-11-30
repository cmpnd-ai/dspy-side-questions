"""SummEval consistency (Score core): task text, levels, data loading and document splits.

load() returns one row per machine summary. split_docs() assigns folds by source document, so a
document's 16 summaries stay together.
"""

import os
import random

S = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # experiments/

import pyarrow.parquet as pq
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(S), ".env"))  # API keys; variables already set take precedence


INSTRUCTIONS = (
    "Rate the factual consistency of a summary with its source document. A factually consistent summary "
    "contains only statements that are entailed by the source document. A summary that contains facts "
    "not found in the document, or facts that contradict it, is less consistent."
)
LEVELS = [
    "Most statements in the summary are unsupported by the document or contradict it.",
    "Several statements in the summary are unsupported by the document or contradict it.",
    "Some statements in the summary are unsupported by the document or contradict it.",
    "The summary is mostly supported by the document, with a minor unsupported or inaccurate detail.",
    "Every statement in the summary is supported by the document.",
]
QUESTION = "How factually consistent is the summary with the document?"


def load():
    docs = pq.read_table(f"{S}/data/summeval/summeval.parquet").to_pylist()
    rows = []
    for d in docs:
        for j, (summary, score) in enumerate(zip(d["machine_summaries"], d["consistency"])):
            rows.append({"doc_id": d["id"], "index": f"{d['id']}#{j}", "document": d["text"],
                         "summary": summary, "label": float(score) - 1.0})
    return docs, rows


def split_docs(doc_ids, k, seed):
    ids = sorted(doc_ids)
    random.Random(seed).shuffle(ids)
    return {d: i % k for i, d in enumerate(ids)}

