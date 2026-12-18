"""Prompts + formatting shared by build_dataset.py (training) and chatbot.py (inference).
IMPORTANT: the chatbot must build prompts with EXACTLY these functions, otherwise the
fine-tuned model sees a different format than it was trained on and quality drops."""
import random
import re

CATS = ["أسلاك وكابلات", "قواطع ولوحات كهربائية", "مفاتيح وبرايز", "إضاءة ولمبات",
        "خراطيم ومواسير كهرباء", "مستلزمات تركيب وتوصيل", "أدوات ومعدات كهربائية", "أخرى"]
PLURAL = {"قطعة": "قطع", "متر": "متر", "لفة 100 متر": "لفات", "علبة": "علب",
          "كرتونة": "كراتين", "طقم": "أطقم", "لوحة": "لوحات"}
INTENTS = ["search", "add_to_cart", "remove_from_cart", "show_cart", "clear_cart",
           "checkout", "confirm", "decline", "other"]
STATES = ["browsing", "awaiting_confirmation"]

SYS_PARSE = (
    "أنت مساعد طلبات لمتجر لوميرا للمستلزمات الكهربائية. اقرأ حالة المحادثة ورسالة العميل "
    "وأخرج JSON فقط بدون أي شرح. الحقول: intent "
    "(search | add_to_cart | remove_from_cart | show_cart | clear_cart | checkout | confirm | decline | other)، "
    "query, category, brand, max_price, in_stock_only, "
    "items (قائمة، لكل عنصر: ref, query, brand, qty). "
    "ref هو رقم المنتج من قائمة آخر المنتجات المعروضة لو العميل أشار إليه (الأول/التاني/ده). "
    "qty هي الكمية المذكورة فقط، و null لو لم تُذكر. confirm و decline تُستخدم فقط لو الحالة awaiting_confirmation. "
    "استخدم null لأي حقل غير مذكور و [] لو مفيش عناصر. الفئات المسموحة: " + "، ".join(CATS)
)
SYS_ANSWER = (
    "أنت مساعد مبيعات لمتجر لوميرا للمستلزمات الكهربائية (إلكترو الهاني). ردّ بالعامية المصرية المهذبة والمختصرة. "
    "اعتمد فقط على المنتجات المسترجعة المرفقة، ولا تخترع أسعاراً أو مخزوناً أو منتجات. "
    "لو مفيش منتج مناسب قل ذلك بوضوح واطلب توضيحاً. لو العميل سأل عن شيء خارج الكهرباء والمتجر اعتذر بلطف ووجّهه."
)


def describe(p):
    return f"{p['name']} ({p['brand']}) بسعر {p['price']} جنيه ({p['unit']})"


def fmt_prod(i, p):
    s = (f"{i}) {p['name']} | الماركة: {p['brand']} | السعر: {p['price']} جنيه ({p['unit']}) "
         f"| المتاح: {p['stock']} | الحد الأدنى للطلب: {p['moq']}")
    if p["mult"] > 1:
        s += f" | مضاعفات: {p['mult']}"
    if p["wh"]:
        s += f" | الجملة: {p['wh']}"
    return s


def cart_summary(cart):
    """cart = list of (product, qty)"""
    if not cart:
        return "فارغة"
    return " ; ".join(f"{p['name']} × {q}" for p, q in cart)


def build_parse_user(message, state, cart, last_results):
    last = "\n".join(f"{i + 1}) {p['name']}" for i, p in enumerate(last_results)) or "لا يوجد"
    return (f"الحالة: {state}\nالسلة: {cart_summary(cart)}\n"
            f"آخر المنتجات المعروضة:\n{last}\nرسالة العميل: {message}")


def build_answer_user(message, products):
    body = "\n".join(fmt_prod(i + 1, p) for i, p in enumerate(products)) if products else "(لا توجد نتائج مطابقة)"
    return f"رسالة العميل: {message}\n\nالمنتجات المسترجعة:\n{body}"


def reference_answer(retrieved, budget=None, target=None, rng=random):
    """Template reply. Used (1) as the training target, (2) as a safe fallback at runtime."""
    if budget:
        ok = [p for p in retrieved if p["price"] <= budget]
        if not ok and retrieved:
            cheapest = min(retrieved, key=lambda p: p["price"])
            return (f"الأصناف المطابقة لطلبك أعلى شوية من ميزانيتك. أقل سعر متاح عندنا: {describe(cheapest)}. "
                    "لو تحب أدورلك على بديل أقرب لميزانيتك قولي.")
        retrieved = ok
    if not retrieved:
        return ("للأسف مش لاقي صنف مطابق لطلبك في الكتالوج حالياً. "
                "ممكن توضحلي المقاس أو الماركة أو الاستخدام عشان أدورلك على أقرب صنف؟")
    if target is not None and target in retrieved:
        retrieved = [target] + [p for p in retrieved if p is not target]
    main, alts = retrieved[0], [p for p in retrieved[1:] if p["stock"] > 0]
    head = rng.choice(["أهلاً بحضرتك، ", "أهلاً بيك، ", "تحت أمرك، "])
    if main["stock"] > 0:
        txt = head + f"متاح عندنا {describe(main)}، والكمية المتاحة {main['stock']}."
        extra = []
        if main["moq"] > 1:
            extra.append(f"الحد الأدنى للطلب {main['moq']}")
        if main["wh"]:
            extra.append(f"وللكميات الكبيرة: {main['wh']}")
        if extra:
            txt += " " + "، ".join(extra) + "."
    else:
        txt = head + f"للأسف {main['name']} مخلص من المخزن حالياً."
    lines = [txt]
    if alts:
        lines.append("وفيه كمان أصناف قريبة منه:")
        for p in alts:
            lines.append(f"- {describe(p)}، المتاح {p['stock']}")
    lines.append("تحب أجهزلك الطلب؟" if main["stock"] > 0
                 else ("تحب أرشحلك واحد من البدائل؟" if alts else "تحب أرشحلك بديل؟"))
    return "\n".join(lines)


def numbers_ok(reply, products, budget=None):
    """Guardrail: every 'X جنيه' price in the reply must come from the retrieved products."""
    allowed = set()
    for p in products:
        allowed.add(str(p["price"]))
        allowed.update(re.findall(r"\d+", p.get("wh") or ""))
    if budget:
        allowed.add(str(budget))
    for m in re.findall(r"(\d[\d,]*)\s*جنيه", reply):
        if m.replace(",", "") not in allowed:
            return False
    return True


GREET_REPLY = "أهلاً بيك في لوميرا للمستلزمات الكهربائية! تحب تدور على أي صنف؟"
THANKS_REPLY = "العفو، تحت أمرك في أي وقت. لو محتاج أي صنف تاني أنا موجود."
OFF_REPLY = ("أنا مساعد متجر لوميرا للمستلزمات الكهربائية، وأقدر أساعدك في الأصناف والأسعار والتوفر. "
             "تحب تسألني عن أي صنف كهرباء؟")


def smalltalk_reply(message):
    if any(w in message for w in ("شكر", "تسلم", "متشكر")):
        return THANKS_REPLY
    if any(w in message for w in ("السلام", "أهلا", "اهلا", "صباح", "مساء", "هاي")):
        return GREET_REPLY
    return OFF_REPLY
