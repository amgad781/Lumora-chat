"""Measure how well the parser (and the replies) do on data/val.jsonl.
   python evaluate.py --mock                    # rule-based baseline (no GPU)
   python evaluate.py --model lumora_lora       # your fine-tuned model
Compare the two numbers: the fine-tuned model should clearly beat the baseline, especially on real
Egyptian-dialect messages. Also add your OWN real test messages to a jsonl and run them through."""
import argparse
import json
import re

from chatbot import UnslothLLM, extract_json
from prompts import SYS_ANSWER, SYS_PARSE
from rules import rule_parse

ap = argparse.ArgumentParser()
ap.add_argument("--val", default="data/val.jsonl")
ap.add_argument("--model", default="lumora_lora")
ap.add_argument("--mock", action="store_true")
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()

llm = None if a.mock else UnslothLLM(a.model)
rows = [json.loads(l) for l in open(a.val, encoding="utf-8")]
if a.limit:
    rows = rows[: a.limit]

n = ok_json = ok_intent = 0
add_n = add_ok = 0
ans_n = ans_bad = 0
for r in rows:
    sysm, user, gold = (m["content"] for m in r["messages"])
    if sysm == SYS_PARSE:
        n += 1
        if llm is None:
            msg = user.split("رسالة العميل: ", 1)[1]
            state = re.search(r"الحالة: (\S+)", user).group(1)
            has_last = "لا يوجد" not in user.split("آخر المنتجات المعروضة:")[1].split("\n")[1]
            pred = rule_parse(msg, state, [1] if has_last else [])
            ok_json += 1
        else:
            pred = extract_json(llm.chat([{"role": "system", "content": sysm}, {"role": "user", "content": user}], 250))
            ok_json += pred is not None
        g = json.loads(gold)
        if pred:
            ok_intent += pred["intent"] == g["intent"]
            if g["intent"] == "add_to_cart":
                add_n += 1
                key = lambda d: [(i.get("ref"), i.get("qty")) for i in d.get("items", [])]
                add_ok += pred["intent"] == "add_to_cart" and key(pred) == key(g)
    elif llm is not None and sysm == SYS_ANSWER:     # hallucination check on replies
        ans_n += 1
        reply = llm.chat([{"role": "system", "content": sysm}, {"role": "user", "content": user}], 300)
        allowed = set(re.findall(r"\d+", user))
        ans_bad += any(x.replace(",", "") not in allowed for x in re.findall(r"(\d[\d,]*)\s*جنيه", reply))

print(f"parse examples        : {n}")
print(f"valid JSON            : {ok_json / n:.1%}")
print(f"intent accuracy       : {ok_intent / n:.1%}")
print(f"add_to_cart ref+qty OK: {add_ok / max(add_n, 1):.1%}  ({add_n} examples)")
if ans_n:
    print(f"replies with a made-up price: {ans_bad}/{ans_n}")
