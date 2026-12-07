"""copilot.py -- the Retention Copilot: build a validated retention brief for one subscriber."""
import json
import sqlite3
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException

import mock_llm
import llm_client
import rag
from features import build_features
from llm_client import call_llm

DB_PATH = "data/tataplay.db"
SNAPSHOT = "2026-03-31"
POLICY_FILES = list(rag.read_policies())
MAX_RETRIES = 2

SYSTEM = ("RETENTION BRIEF. You write a short retention brief for the retention desk. "
          "Reply with one JSON object only and nothing else, with the keys subscriber_id, risk_band, "
          "recommended_action and policy_source. Use only the policy context given, and put the file name "
          "of the policy you used in policy_source.")


class RetentionBrief(BaseModel):
    """The structure every retention brief must follow."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


parser = PydanticOutputParser(pydantic_object=RetentionBrief)
_cache = {}


def _resources():
    """Load the saved model, the segments and the policy collection once, then reuse them."""
    if not _cache:
        _cache["model"] = joblib.load("outputs/churn_model.joblib")
        _cache["segments"] = pd.read_csv("outputs/segments.csv").set_index("subscriber_id")["segment_name"]
        _cache["collection"] = rag.build_collection(400, 60)
    return _cache


def risk_band(probability):
    """High if the probability is at least 0.40, Medium if at least 0.20, otherwise Low."""
    return "High" if probability >= 0.40 else ("Medium" if probability >= 0.20 else "Low")


def read_from_database(subscriber_id):
    """Read one subscriber with SQL. Returns (tenure_months, n_failed_6m, subscribers frame, recharges frame)."""
    con = sqlite3.connect(DB_PATH)
    tenure = con.execute("SELECT tenure_months FROM subscribers WHERE subscriber_id = ?", (subscriber_id,)).fetchone()[0]
    # a SUM over zero rows is NULL in SQL, so COALESCE turns it into 0
    n_failed = con.execute(
        "SELECT COALESCE(SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END), 0) FROM recharges "
        "WHERE subscriber_id = ? AND recharge_date <= ?", (subscriber_id, SNAPSHOT)).fetchone()[0]
    subs = pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?", con, params=(subscriber_id,))
    rech = pd.read_sql_query("SELECT * FROM recharges WHERE subscriber_id = ?", con, params=(subscriber_id,))
    con.close()
    # SQLite gives a missing text value as Python None; turn it into NaN so the pipeline imputes it
    subs = subs.replace({None: np.nan})
    return int(tenure), int(n_failed), subs, rech


def check_brief(brief, subscriber_id, band):
    """Our own consistency checks. Returns an error sentence, or None if the brief is consistent."""
    if brief.subscriber_id != subscriber_id:
        return f"subscriber_id must be {subscriber_id}, not {brief.subscriber_id}"
    if brief.risk_band != band:
        return f"risk_band must be {band}, not {brief.risk_band}"
    if brief.policy_source not in POLICY_FILES:
        return f"policy_source must be the name of a real policy file, not {brief.policy_source}"
    return None


def build_brief(subscriber_id):
    """Build one validated retention brief. Returns a dict with the facts, status, attempts and the brief."""
    res = _resources()
    tenure, n_failed, subs, rech = read_from_database(subscriber_id)

    # same feature function as Part B, then re-score with the saved model
    row = build_features(subs, rech)
    assert int(row["n_failed_6m"].iloc[0]) == n_failed, "SQL and build_features disagree on failed recharges"
    probability = float(res["model"].predict_proba(row)[:, 1][0])
    band = risk_band(probability)
    segment = res["segments"][subscriber_id]

    query = f"retention offer for a {band} risk subscriber with {tenure} months tenure and {n_failed} failed recharges"
    chunks = rag.retrieve(res["collection"], query, 3)
    context = "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks)
    user = (f"FACTS:\nsubscriber_id: {subscriber_id}\nrisk_band: {band}\ntenure_months: {int(tenure)}\n"
            f"failed_recharges_6m: {int(n_failed)}\nsegment: {segment}\n\nPOLICY CONTEXT:\n{context}")
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]

    brief, status, error = None, "manual_review", ""
    for attempt in range(1, MAX_RETRIES + 2):
        reply = call_llm(messages)
        try:
            candidate = parser.parse(reply)
            problem = check_brief(candidate, subscriber_id, band)
            if problem:
                raise OutputParserException(problem)
            brief, status = candidate, "valid"
            break
        except OutputParserException as e:
            error = str(e)
            messages = messages + [{"role": "assistant", "content": reply},
                                   {"role": "user", "content": f"VALIDATION ERROR: {error}\nReturn a corrected JSON object only."}]
    return {"subscriber_id": subscriber_id, "churn_probability": round(probability, 4), "risk_band": band,
            "tenure_months": int(tenure), "failed_recharges_6m": int(n_failed), "segment": segment,
            "status": status, "attempts": attempt, "brief": json.loads(brief.model_dump_json()) if brief else None}


if __name__ == "__main__":
    priority = pd.read_csv("outputs/retention_priority.csv")
    mock_llm.reset()
    results = []
    for sid, stored in zip(priority["subscriber_id"], priority["churn_probability"]):
        r = build_brief(sid)
        assert round(r["churn_probability"], 4) == round(stored, 4), f"re-scored probability differs for {sid}"
        results.append(r)
    with open("outputs/retention_briefs.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    df = pd.DataFrame(results)
    print("briefs:", len(df), "| valid:", int((df["status"] == "valid").sum()))
    print("\nper risk band:\n" + df["risk_band"].value_counts().to_string())
    actions = df["brief"].map(lambda b: b["recommended_action"] if b else "none")
    print("\nper recommended action:\n" + actions.value_counts().to_string())

    def expected(r):
        """The rule written in the retention offers policy."""
        if r["risk_band"] != "High":
            return "No retention offer applies; keep monitoring the account."
        if r["failed_recharges_6m"] >= 3:
            return "Offer an auto-renew setup call and a 7 day grace extension."
        if r["tenure_months"] >= 12:
            return "Offer a loyalty discount of 15 percent on the next three recharges."
        return "Offer a free add-on pack for 2 months."

    follows = [r["brief"] is not None and r["brief"]["recommended_action"] == expected(r) for r in results]
    sources = [r["brief"] is not None and r["brief"]["policy_source"] == "retention_offers_policy.txt" for r in results]
    print("\nbriefs that follow the policy rule:", sum(follows), "of", len(results))
    print("briefs with retention_offers_policy.txt as source:", sum(sources), "of", len(results))
    print("\nclosest to the High cut-off (0.40):")
    print(df.assign(gap=(df["churn_probability"] - 0.40).abs()).sort_values("gap").head(3)[
        ["subscriber_id", "churn_probability", "risk_band"]].to_string(index=False))
    print("\nsaved outputs/retention_briefs.jsonl lines:", len(results))