"""Interactive Lumora shopping chatbot.

  python chatbot.py --model lumora_lora          # fine-tuned model via Unsloth (needs a GPU)
  python chatbot.py --mock                       # no GPU: rule-based parser + template replies (tests the flow)
  python chatbot.py --model lumora_lora --ui     # same, with a Gradio web chat UI

Design: the LLM does the language work (understand the message -> JSON intent, write friendly replies).
CODE does everything that must be exact: search, stock/MOQ checks, cart, totals and the order JSON file.
"""
import argparse
import datetime as dt
import json
import os
import re

from catalog import Catalog
from prompts import (SYS_ANSWER, SYS_PARSE, INTENTS, build_answer_user, build_parse_user,
                     numbers_ok, reference_answer, smalltalk_reply)
from rules import rule_parse


# --------------------------------------------------------------------- LLM backend (Unsloth)
class UnslothLLM:
    def __init__(self, model_path, max_seq_length=2048, load_in_4bit=True):
        from unsloth import FastLanguageModel  # import first, as Unsloth recommends
        self.model, self.tok = FastLanguageModel.from_pretrained(
            model_name=model_path, max_seq_length=max_seq_length, load_in_4bit=load_in_4bit)
        FastLanguageModel.for_inference(self.model)

    def chat(self, messages, max_new_tokens=300, temperature=0.0):
        inputs = self.tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                              return_tensors="pt", return_dict=True).to(self.model.device)
        kw = dict(do_sample=True, temperature=temperature, top_p=0.9) if temperature > 0 else dict(do_sample=False)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, use_cache=True, **kw)
        return self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def extract_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if d.get("intent") not in INTENTS:
        return None
    d.setdefault("items", [])
    d["items"] = [it for it in (d.get("items") or []) if isinstance(it, dict)]
    return d


# --------------------------------------------------------------------- the bot
class Bot:
    def __init__(self, catalog, llm=None, orders_dir="orders"):
        self.cat, self.llm, self.orders_dir = catalog, llm, orders_dir
        self.state = "browsing"          # browsing | awaiting_confirmation
        self.cart = {}                   # product code/name -> [product, qty]
        self.last = []                   # products shown last (for "الأول / التاني")
        self.pending_qty = None          # quantity waiting for a clarification answer
        self.debug = False

    # ---- helpers
    def cart_list(self):
        return [(p, q) for p, q in self.cart.values()]

    def total(self):
        return sum(p["price"] * q for p, q in self.cart_list())

    def cart_text(self):
        lines = [f"{i}) {p['name']} — {q} × {p['price']:,} = {p['price'] * q:,} جنيه"
                 for i, (p, q) in enumerate(self.cart_list(), 1)]
        return "\n".join(lines) + f"\nالإجمالي: {self.total():,} جنيه"

    def parse(self, message):
        if self.llm is None:
            return rule_parse(message, self.state, self.last)
        user = build_parse_user(message, self.state, self.cart_list(), self.last)
        raw = self.llm.chat([{"role": "system", "content": SYS_PARSE}, {"role": "user", "content": user}],
                            max_new_tokens=250)
        d = extract_json(raw)
        if self.debug:
            print(f"   [parse raw] {raw}")
        return d or rule_parse(message, self.state, self.last)   # fallback if JSON is broken

    def answer(self, message, products, budget=None, fallback=None):
        ref = fallback or reference_answer(products, budget, products[0] if products else None)
        if self.llm is None:
            return ref
        reply = self.llm.chat([{"role": "system", "content": SYS_ANSWER},
                               {"role": "user", "content": build_answer_user(message, products)}],
                              max_new_tokens=300, temperature=0.2)
        # guardrail: never show a price that is not in the retrieved products
        return reply if (reply and numbers_ok(reply, products, budget)) else ref

    # ---- main entry
    def handle(self, message):
        d = self.parse(message)
        intent = d["intent"]
        if self.debug:
            print(f"   [intent] {intent} | state={self.state} | {json.dumps(d, ensure_ascii=False)}")
        fn = getattr(self, f"_on_{intent}")
        return fn(message, d)

    # ---- intents
    def _on_search(self, message, d):
        self.state = "browsing" if self.state == "awaiting_confirmation" else self.state
        res = self.cat.search(d.get("query") or message, k=3, category=d.get("category"), brand=d.get("brand"),
                              in_stock_only=d.get("in_stock_only"))
        products = [p for p, _ in res]
        self.last = products
        return self.answer(message, products, d.get("max_price"))

    def _on_other(self, message, d):
        return self.answer(message, [], fallback=smalltalk_reply(message))

    def _resolve(self, it):
        """-> (product | None, candidates | None, error | None)"""
        ref = it.get("ref")
        if isinstance(ref, int) and 1 <= ref <= len(self.last):
            return self.last[ref - 1], None, None
        q = it.get("query")
        if not q:
            return None, None, "مفهمتش تقصد أنهي صنف. ممكن توضحلي اسمه أو مواصفاته؟"
        res = self.cat.search(q, k=4, brand=it.get("brand"))
        if not res:
            return None, None, f"مش لاقي صنف مطابق لـ «{q}» في الكتالوج. ممكن توضح أكتر؟"
        top = res[0][1]
        close = [p for p, s in res if top - s < 0.05]
        if len(close) > 1:
            return None, close[:4], None
        return res[0][0], None, None

    def _validate(self, p, qty):
        cur = self.cart[p["name"]][1] if p["name"] in self.cart else 0
        total = cur + qty
        if p["stock"] <= 0:
            return f"للأسف {p['name']} مخلص من المخزن حالياً."
        if total < p["moq"]:
            return f"الحد الأدنى لطلب {p['name']} هو {p['moq']} {p['unit']}."
        if p["mult"] > 1 and total % p["mult"] != 0:
            return f"{p['name']} بيتباع بمضاعفات {p['mult']} (مثلاً {p['mult']} أو {2 * p['mult']})."
        if total > p["stock"]:
            return f"المتاح من {p['name']} هو {p['stock']} بس، وحضرتك محتاج {total}."
        return None

    def _on_add_to_cart(self, message, d):
        self.state = "browsing"
        msgs, items = [], d.get("items") or []
        if not items:
            return "تحب تضيف أنهي صنف وكمية كام؟"
        for it in items:
            qty = it.get("qty")
            qty = int(qty) if isinstance(qty, (int, float)) and qty > 0 else None
            if qty is None and self.pending_qty and it.get("ref"):
                qty = self.pending_qty
            qty = qty or 1
            p, cands, err = self._resolve(it)
            if err:
                msgs.append(err); continue
            if cands:   # ambiguous -> ask which one
                self.last, self.pending_qty = cands, qty
                opts = "\n".join(f"{i}) {c['name']} — {c['price']:,} جنيه ({c['unit']})" for i, c in enumerate(cands, 1))
                msgs.append(f"لقيت أكتر من اختيار، قصدك أنهي واحد؟ قولي رقمه:\n{opts}")
                break
            bad = self._validate(p, qty)
            if bad:
                msgs.append(bad); continue
            self.pending_qty = None
            if p["name"] in self.cart:
                self.cart[p["name"]][1] += qty
            else:
                self.cart[p["name"]] = [p, qty]
            msgs.append(f"تمام ✅ ضفت {qty} × {p['name']} ({p['price']:,} جنيه للوحدة).")
        if self.cart and not any("قصدك أنهي" in m for m in msgs):
            msgs.append("تحب تضيف حاجة تانية ولا نكمل الطلب؟")
        return "\n".join(msgs)

    def _on_remove_from_cart(self, message, d):
        self.state = "browsing"
        if not self.cart:
            return "الطلب فاضي أصلاً."
        out = []
        for it in d.get("items") or []:
            res = self.cat.search(it.get("query") or "", k=1, restrict=[p for p, _ in self.cart_list()], min_score=0.2)
            if not res:
                out.append("مش لاقي الصنف ده في الطلب."); continue
            p = res[0][0]
            qty = it.get("qty")
            if isinstance(qty, int) and 0 < qty < self.cart[p["name"]][1]:
                self.cart[p["name"]][1] -= qty
                out.append(f"قللت {qty} من {p['name']}.")
            else:
                del self.cart[p["name"]]
                out.append(f"شيلت {p['name']} من الطلب.")
        return "\n".join(out or ["تحب أشيل أنهي صنف؟"]) + ("\n" + self.cart_text() if self.cart else "\nالطلب بقى فاضي.")

    def _on_show_cart(self, message, d):
        return ("الطلب الحالي:\n" + self.cart_text()) if self.cart else "الطلب لسه فاضي. تحب تضيف أنهي صنف؟"

    def _on_clear_cart(self, message, d):
        self.cart.clear(); self.state = "browsing"; self.pending_qty = None
        return "تمام، مسحت الطلب. نبدأ من الأول؟"

    def _on_checkout(self, message, d):
        if not self.cart:
            return "الطلب لسه فاضي. قولي تحب تطلب إيه وكمية كام."
        self.state = "awaiting_confirmation"
        return ("ده ملخص طلبك:\n" + self.cart_text() +
                "\n\nتأكد الطلب؟ (قولي «أيوه أكد» أو «لا» لو عايز تعدل)")

    def _on_confirm(self, message, d):
        if self.state != "awaiting_confirmation":
            return self._on_checkout(message, d) if self.cart else self._on_other(message, d)
        path = self.save_order()
        self.cart.clear(); self.state = "browsing"; self.last = []
        return f"تم تأكيد طلبك ✅ وحفظته في الملف: {path}\nشكراً لتعاملك مع لوميرا!"

    def _on_decline(self, message, d):
        self.state = "browsing"
        return "تمام، الطلب لسه مفتوح. تحب تعدل أو تضيف حاجة؟\n" + self.cart_text()

    # ---- order file
    def save_order(self):
        os.makedirs(self.orders_dir, exist_ok=True)
        now = dt.datetime.now()
        oid = "ORD-" + now.strftime("%Y%m%d-%H%M%S")
        order = {
            "order_id": oid, "created_at": now.isoformat(timespec="seconds"), "currency": "EGP", "status": "confirmed",
            "items": [{"code": p["code"], "name": p["name"], "brand": p["brand"], "category": p["cat"], "unit": p["unit"],
                       "qty": q, "unit_price": p["price"], "line_total": p["price"] * q,
                       "wholesale_note": p["wh"] or None} for p, q in self.cart_list()],
            "items_count": len(self.cart), "total": self.total(),
        }
        path = os.path.join(self.orders_dir, f"{oid}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(order, f, ensure_ascii=False, indent=2)
        return path


# --------------------------------------------------------------------- CLI / UI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default="data/catalog.csv")
    ap.add_argument("--model", default="lumora_lora", help="folder of the Unsloth LoRA/merged model")
    ap.add_argument("--mock", action="store_true", help="no GPU: rule-based parser + template replies")
    ap.add_argument("--ui", action="store_true", help="launch a Gradio web chat")
    ap.add_argument("--orders", default="orders")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()

    bot = Bot(Catalog.from_csv(a.catalog), None if a.mock else UnslothLLM(a.model), a.orders)
    bot.debug = a.debug
    if a.ui:
        import gradio as gr
        gr.ChatInterface(lambda msg, hist: bot.handle(msg), title="لوميرا — مساعد الطلبات").launch(share=True)
        return
    print("لوميرا للمستلزمات الكهربائية — اكتب رسالتك (exit للخروج)")
    while True:
        try:
            msg = input("\nأنت: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if msg.lower() in ("exit", "quit", "خروج"):
            break
        if msg:
            print("\nالبوت:", bot.handle(msg))


if __name__ == "__main__":
    main()
