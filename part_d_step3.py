"""Part D task 3: validated structured extraction with retry and graceful failure."""
import json
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException

import mock_llm
import llm_client
from llm_client import call_llm

ROLE = {"system": "system", "human": "user", "ai": "assistant"}


class TicketRecord(BaseModel):
    """The structure every extracted ticket must follow."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


# show what Pydantic does with three hand-made inputs
print("=== Pydantic demonstration ===")
ok = TicketRecord(subscriber_id="TP00001", category="billing", urgency="3", wants_refund=False)
print('urgency "3" (a string) becomes:', repr(ok.urgency), type(ok.urgency).__name__)
for label, kwargs in [("urgency=9", dict(category="billing", urgency=9, wants_refund=False)),
                      ('category="refund"', dict(category="refund", urgency=3, wants_refund=False))]:
    try:
        TicketRecord(**kwargs)
    except ValidationError as e:
        err = e.errors()[0]
        print(f"{label}: ValidationError -> field = {err['loc'][0]}, error type = {err['type']}")

# the chain: prompt | function | parser
parser = PydanticOutputParser(pydantic_object=TicketRecord)
prompt = ChatPromptTemplate.from_messages([
    ("system", "TICKET EXTRACTOR. Read the customer ticket and extract the fields. "
               "Reply with one JSON object only and nothing else.\n{format_instructions}"),
    ("human", "{ticket}"),                      # exactly the ticket text: no prefix, no suffix
]).partial(format_instructions=parser.get_format_instructions())

LAST = {"reply": ""}                            # remembers the raw reply of the latest call


def llm_step(prompt_value):
    """Chain step: turn the prompt into API messages, call the model, return the text."""
    messages = [{"role": ROLE[m.type], "content": m.content} for m in prompt_value.to_messages()]
    LAST["reply"] = call_llm(messages)
    return LAST["reply"]


chain = prompt | llm_step | parser
MAX_RETRIES = 2


def extract(ticket_text):
    """Extract one ticket. Retries up to 2 times, showing the model its own mistake. Never crashes.

    Returns (record or None, status, attempts, first_failure_kind or None).
    """
    messages = [{"role": ROLE[m.type], "content": m.content} for m in prompt.invoke({"ticket": ticket_text}).to_messages()]
    first_failure = None
    try:
        return chain.invoke({"ticket": ticket_text}), "valid", 1, None
    except OutputParserException as e:
        error = str(e)
        try:
            json.loads(LAST["reply"])
            first_failure = "valid JSON but breaks the schema"
        except ValueError:
            first_failure = "not valid JSON"
    for attempt in range(2, MAX_RETRIES + 2):
        messages = messages + [{"role": "assistant", "content": LAST["reply"]},
                               {"role": "user", "content": f"VALIDATION ERROR: {error}\nReturn a corrected JSON object only."}]
        reply = call_llm(messages)
        LAST["reply"] = reply
        try:
            return parser.parse(reply), "valid", attempt, first_failure
        except OutputParserException as e:
            error = str(e)
    return None, "manual_review", MAX_RETRIES + 1, first_failure


# process all 150 tickets in file order
tickets = pd.read_csv("data/raw/tickets.csv")
mock_llm.reset()
llm_client.STATS["rate_limited"] = 0
rows, kinds = [], []
for tid, text in zip(tickets["ticket_id"], tickets["text"]):
    record, status, attempts, first_failure = extract(text)
    if first_failure:
        kinds.append(first_failure)
    rows.append({"ticket_id": tid, "status": status, "attempts": attempts,
                 "record": json.loads(record.model_dump_json()) if record else None})

with open("outputs/ticket_extractions.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")

# report
df = pd.DataFrame(rows)
print("\n=== outcome ===")
print("valid on first attempt   :", int(((df["status"] == "valid") & (df["attempts"] == 1)).sum()))
print("valid after one retry    :", int(((df["status"] == "valid") & (df["attempts"] == 2)).sum()))
print("valid after two retries  :", int(((df["status"] == "valid") & (df["attempts"] == 3)).sum()))
print("manual_review            :", int((df["status"] == "manual_review").sum()))
print("first-attempt failures   :", len(kinds))
print("  reply is not valid JSON:", kinds.count("not valid JSON"))
print("  valid JSON, breaks schema:", kinds.count("valid JSON but breaks the schema"))
print("rate-limited responses recovered:", llm_client.STATS["rate_limited"])
good = [r["record"] for r in rows if r["record"]]
print("valid records:", len(good), "| wants_refund true:", sum(r["wants_refund"] for r in good),
      "| null subscriber_id:", sum(r["subscriber_id"] is None for r in good))
print("saved outputs/ticket_extractions.jsonl lines:", len(rows))