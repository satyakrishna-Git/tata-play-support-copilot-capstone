"""rag.py -- retrieval-augmented policy assistant: chunk, embed, store, retrieve, answer.

Embedding model: Chroma's ONNXMiniLM_L6_V2 function. It runs the same all-MiniLM-L6-v2 model as
sentence-transformers, without needing PyTorch. (The model downloads once, about 80 MB, no key or account.)
"""
import glob
import os
import re

import chromadb

import mock_llm
from llm_client import call_llm

POLICY_DIR = os.path.join("data", "policies")
FALLBACK = "I don't have enough information to answer that."
GROUNDED_SYSTEM = ("POLICY ASSISTANT. Answer the question using only the context below. "
                   "If the context does not contain the answer, say that you do not have enough information.")
UNGROUNDED_SYSTEM = "POLICY ASSISTANT. Answer the question."


def get_embedding_function():
    """Return the embedding function used for every policy chunk and every question."""
    from chromadb.utils import embedding_functions
    return embedding_functions.ONNXMiniLM_L6_V2()


def read_policies():
    """Read the five policy text files. Returns {file name: full text}, sorted by file name."""
    policies = {}
    for path in sorted(glob.glob(os.path.join(POLICY_DIR, "*.txt"))):
        with open(path) as f:
            policies[os.path.basename(path)] = f.read()
    return policies


def chunk_text(text, size=400, overlap=60):
    """Cut text into overlapping chunks. Starts are 0, size-overlap, 2*(size-overlap), ...

    A start is used only while start + overlap < len(text), so no chunk holds only text
    that the previous chunk already covered.
    """
    chunks, start = [], 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def build_collection(size=400, overlap=60):
    """Chunk every policy file and store the chunks in an in-memory Chroma collection (cosine distance)."""
    client = chromadb.Client()
    name = f"policies_{size}_{overlap}"
    try:
        client.delete_collection(name)
    except Exception:
        pass
    ef = get_embedding_function()
    try:
        collection = client.create_collection(name, embedding_function=ef,
                                              configuration={"hnsw": {"space": "cosine"}})
    except TypeError:
        collection = client.create_collection(name, embedding_function=ef, metadata={"hnsw:space": "cosine"})
    ids, docs, metas = [], [], []
    for source, text in read_policies().items():
        for i, chunk in enumerate(chunk_text(text, size, overlap)):
            ids.append(f"{source}::{i}")
            docs.append(chunk)
            metas.append({"source": source, "chunk": i})
    collection.add(ids=ids, documents=docs, metadatas=metas)
    return collection


def retrieve(collection, query, k=3):
    """Return the k most similar chunks as a list of {source, chunk, similarity, text}. similarity = 1 - distance."""
    res = collection.query(query_texts=[query], n_results=k)
    out = []
    for meta, dist, doc in zip(res["metadatas"][0], res["distances"][0], res["documents"][0]):
        out.append({"source": meta["source"], "chunk": meta["chunk"], "similarity": 1 - dist, "text": doc})
    return out


def keyword_baseline(question, policies):
    """Pick the policy file that shares the most words with the question (stop words removed; ties go to the first file name)."""
    q = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    best, best_n = None, -1
    for name in sorted(policies):
        n = len(q & (set(re.findall(r"[a-z]+", policies[name].lower())) - mock_llm.STOP))
        if n > best_n:
            best, best_n = name, n
    return best


def build_user_message(question, chunks):
    """CONTEXT: newline, each chunk preceded by [file name] on its own line, blank lines between, then QUESTION."""
    context = "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks)
    return f"CONTEXT:\n{context}\n\nQUESTION:\n{question}"


def answer(collection, question, threshold=None, grounded=True, k=3):
    """Answer a policy question. Returns (answer text, list of source files, best similarity).

    Grounded: if the best similarity is below the threshold, return the fallback sentence WITHOUT calling the model;
    otherwise ask the model to answer using only the retrieved context. Ungrounded: no threshold, plain prompt.
    """
    chunks = retrieve(collection, question, k)
    best = chunks[0]["similarity"]
    if grounded and threshold is not None and best < threshold:
        return FALLBACK, [], best
    system = GROUNDED_SYSTEM if grounded else UNGROUNDED_SYSTEM
    text = call_llm([{"role": "system", "content": system},
                     {"role": "user", "content": build_user_message(question, chunks)}])
    return text, [c["source"] for c in chunks], best