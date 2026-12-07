"""Part D task 1: show that call_llm behaves as specified."""
import mock_llm
import llm_client
from llm_client import call_llm, chat, LLMError

HEAD = {"Authorization": "Bearer abc", "Content-Type": "application/json"}
BODY = {"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "hello"}]}

# (a) errors that must NOT be retried
mock_llm.reset()
r = mock_llm.post(mock_llm.URL, headers={"Content-Type": "application/json"}, json=BODY)
print("(a) no Authorization header ->", r.status_code)
r = mock_llm.post("https://example.com/wrong", headers=HEAD, json=BODY)
print("(a) wrong URL ->", r.status_code)
mock_llm.reset()
try:
    chat([])                      # empty messages list -> 400
except LLMError as e:
    print("(a) client raised a clear error:", str(e)[:60], "| calls to post:", mock_llm._state["calls"], "(no retry)")

# (b) max_tokens=3 cuts the answer
mock_llm.reset()
out = chat([{"role": "user", "content": "Tell me about yourself"}], max_tokens=3)
print("(b) finish_reason ->", out["finish_reason"], "| text ->", out["text"])

# (c) the model has no memory
mock_llm.reset()
alone = call_llm([{"role": "user", "content": "What is my name?"}])
print("(c) alone ->", alone)
mock_llm.reset()
history = [{"role": "user", "content": "My name is Asha."},
           {"role": "assistant", "content": "Nice to meet you, Asha."},
           {"role": "user", "content": "What is my name?"}]
print("(c) with history ->", call_llm(history))

# (d) 30 simple calls, retries recover from the rate limits
mock_llm.reset()
llm_client.STATS["rate_limited"] = 0
for i in range(30):
    call_llm([{"role": "user", "content": f"hello {i}"}])
print("(d) rate-limited responses recovered:", llm_client.STATS["rate_limited"],
      "| total calls to post:", mock_llm._state["calls"])
