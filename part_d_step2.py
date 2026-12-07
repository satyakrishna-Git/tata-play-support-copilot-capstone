"""Part D task 2: prompt design and few-shot ticket classification with LangChain."""
import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import mock_llm
import llm_client
from llm_client import call_llm

LABELS = ["billing", "signal", "plan_change", "cancellation"]
ROLE = {"system": "system", "human": "user", "ai": "assistant"}      # LangChain message type -> API role

tickets = pd.read_csv("data/raw/tickets.csv")
tickets = tickets[tickets["text"].str.strip() != "..."].reset_index(drop=True)      # drop the 4 unreadable tickets
shots = pd.read_csv("data/raw/few_shot_examples.csv")
print("readable tickets:", len(tickets), "| few-shot examples:", len(shots))

# three system prompts (no curly braces inside, because LangChain treats {x} as a variable)
WEAK = "TICKET CLASSIFIER. Classify the ticket."

STRONG = ("TICKET CLASSIFIER. You are a support-desk assistant for a TV and broadband company. "
          "Your task is to read one customer ticket and decide what it is about. "
          "The only allowed labels are: billing, signal, plan_change, cancellation. "
          "Respond with only the label, in lower case, and nothing else. "
          "Do not create new labels and do not explain.")

EXAMPLES = "\n\n".join(f"Ticket: {t}\nLabel: {l}" for t, l in zip(shots["text"], shots["label"]))
FEW_SHOT = STRONG + "\n\nHere are labelled examples:\n\n" + EXAMPLES


def llm_step(prompt_value):
    """A plain function for the chain: turn the prompt into API messages, call the model, return the text."""
    messages = [{"role": ROLE[m.type], "content": m.content} for m in prompt_value.to_messages()]
    return call_llm(messages)


def run(system_prompt):
    """Run all readable tickets through prompt | llm_step | StrOutputParser. Returns (outputs, recovered 429s)."""
    prompt = ChatPromptTemplate.from_messages([("system", system_prompt), ("human", "{ticket}")])
    chain = prompt | llm_step | StrOutputParser()
    mock_llm.reset()
    llm_client.STATS["rate_limited"] = 0
    outputs = [chain.invoke({"ticket": t}).strip() for t in tickets["text"]]
    return outputs, llm_client.STATS["rate_limited"]


results = {}
print("\n=== results ===")
for name, system_prompt in [("weak", WEAK), ("zero_shot", STRONG), ("few_shot", FEW_SHOT)]:
    out, recovered = run(system_prompt)
    results[name] = out
    valid = sum(o in LABELS for o in out)
    correct = sum(o == t for o, t in zip(out, tickets["true_category"]))
    print(f"{name:10s}: valid labels = {valid}/146 | correct = {correct} ({correct / 146:.2%}) | recovered rate limits = {recovered}")

# save outputs/ticket_classification.csv
out_df = pd.DataFrame({"ticket_id": tickets["ticket_id"], "true_category": tickets["true_category"],
                       "zero_shot": results["zero_shot"], "few_shot": results["few_shot"]})
out_df.to_csv("outputs/ticket_classification.csv", index=False)
print("\nsaved outputs/ticket_classification.csv rows:", len(out_df))

# the tickets that few-shot still gets wrong
wrong = out_df[out_df["few_shot"] != out_df["true_category"]].merge(tickets[["ticket_id", "text"]], on="ticket_id")
print("\nfew-shot mistakes:", len(wrong))
pd.set_option("display.max_colwidth", 120); pd.set_option("display.width", 250)
print(wrong[["ticket_id", "true_category", "few_shot", "text"]].to_string(index=False))
