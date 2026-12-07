"""Part D task 4: retrieval-augmented policy assistant (chunk, embed, retrieve, calibrate, ground)."""
import pandas as pd

import mock_llm
import llm_client
import rag

policies = rag.read_policies()
ev = pd.read_csv("data/raw/policy_eval.csv").fillna("")
answerable = ev[ev["expected_file"] != ""].reset_index(drop=True)
unanswerable = ev[ev["expected_file"] == ""].reset_index(drop=True)


def contains(answer, fact):
    """True if the fact is in the answer, ignoring case and stray line breaks."""
    return fact.lower() in " ".join(answer.split()).lower()


# (a) chunking
print("=== (a) chunks, size 400 overlap 60 ===")
counts = {name: len(rag.chunk_text(text)) for name, text in policies.items()}
print(counts, "| total:", sum(counts.values()))

# (b) embed and store
collection = rag.build_collection(400, 60)
print("\n=== (b) collection built: chunks stored =", collection.count(),
      "| embedding: all-MiniLM-L6-v2 through Chroma ONNXMiniLM_L6_V2 | distance: cosine ===")

# (c) evaluate retrieval
hits3 = top1_ok = 0
ans_sims, un_sims = [], []
for _, r in answerable.iterrows():
    chunks = rag.retrieve(collection, r["question"], 3)
    hits3 += r["expected_file"] in [c["source"] for c in chunks]
    top1_ok += chunks[0]["source"] == r["expected_file"]
    ans_sims.append(chunks[0]["similarity"])
print("\n=== (c) retrieval on the 12 answerable questions ===")
print("correct file in top 3:", hits3, "of 12 | correct file at top 1:", top1_ok, "of 12")
print("top-1 similarity range:", round(min(ans_sims), 3), "to", round(max(ans_sims), 3), "| mean:", round(sum(ans_sims) / 12, 3))

print("\nthe 4 unanswerable questions (top-1 similarity, file it would pull):")
for _, r in unanswerable.iterrows():
    top = rag.retrieve(collection, r["question"], 1)[0]
    un_sims.append(top["similarity"])
    print(f"  {top['similarity']:.3f}  {top['source']:32s} {r['question']}")

kw_ok = sum(rag.keyword_baseline(q, policies) == f for q, f in zip(answerable["question"], answerable["expected_file"]))
print("\nkeyword baseline top-1 correct:", kw_ok, "of 12")

# (d) calibrate the rejection threshold, then ground the answers
threshold = (min(ans_sims) + max(un_sims)) / 2
margin = min(ans_sims) - max(un_sims)
print("\n=== (d) rejection threshold ===")
print("lowest answerable top-1:", round(min(ans_sims), 3), "| highest unanswerable top-1:", round(max(un_sims), 3))
print("threshold (midpoint):", round(threshold, 3), "| margin between the two ranges:", round(margin, 3))

mock_llm.reset(); llm_client.STATS["rate_limited"] = 0
grounded = [rag.answer(collection, q, threshold, grounded=True) for q in ev["question"]]
mock_llm.reset()
ungrounded = [rag.answer(collection, q, None, grounded=False) for q in ev["question"]]

rows = []
for (_, r), g, u in zip(ev.iterrows(), grounded, ungrounded):
    top = rag.retrieve(collection, r["question"], 3)
    rows.append({"question": r["question"], "expected_file": r["expected_file"], "expected_fact": r["expected_fact"],
                 "top1_source": top[0]["source"], "top1_similarity": round(top[0]["similarity"], 4),
                 "hit_at_3": r["expected_file"] in [c["source"] for c in top] if r["expected_file"] else "",
                 "grounded_answer": " ".join(g[0].split()), "ungrounded_answer": u[0]})
pd.DataFrame(rows).to_csv("outputs/rag_eval.csv", index=False)

ans_only = [g for g, (_, rr) in zip(grounded, ev.iterrows()) if rr["expected_file"]]
fact_ok = sum(contains(g[0], f) for g, f in zip(ans_only, answerable["expected_fact"]))
fallback_ok = sum(g[0] == rag.FALLBACK for g, (_, rr) in zip(grounded, ev.iterrows()) if not rr["expected_file"])
print("grounded answers containing the expected fact:", fact_ok, "of 12")
print("unanswerable questions given the fallback sentence:", fallback_ok, "of 4")
print("ungrounded: distinct answers over all 16 questions =", len(set(u[0] for u in ungrounded)))
print("ungrounded answer:", ungrounded[0][0])
print("saved outputs/rag_eval.csv rows:", len(rows))

# (e) smaller chunks
print("\n=== (e) chunk size 200, overlap 30 ===")
small = rag.build_collection(200, 30)
print("chunks stored:", small.count())
facts_in_top3 = sum(any(f.lower() in c["text"].lower() for c in rag.retrieve(small, q, 3))
                    for q, f in zip(answerable["question"], answerable["expected_fact"]))
print("expected fact appears in the top-3 chunks:", facts_in_top3, "of 12")
mock_llm.reset()
g_no_thr = sum(contains(rag.answer(small, q, None, grounded=True)[0], f)
               for q, f in zip(answerable["question"], answerable["expected_fact"]))
mock_llm.reset()
g_thr = sum(contains(rag.answer(small, q, threshold, grounded=True)[0], f)
            for q, f in zip(answerable["question"], answerable["expected_fact"]))
print("grounded answers containing the fact (no threshold):", g_no_thr, "of 12")
print("grounded answers containing the fact (with the threshold from d):", g_thr, "of 12")