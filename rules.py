"""Rule-based parser with the SAME output schema as the fine-tuned model.
Uses: (1) --mock mode (test the whole flow without a GPU), (2) fallback when the model returns bad JSON,
(3) a baseline to compare the fine-tuned model against (evaluate.py --mock)."""
import re

from catalog import normalize

YES = {"ايوه", "ايوا", "اه", "تمام", "اكد", "اكيد", "ماشي", "اوكي", "اوكيه", "موافق", "كمل", "yes", "ok"}
NO = {"لا", "لاء", "استني", "استنى", "اعدل", "عدل", "مش", "غير"}
UNITS = r"(?:لفات|لفه|لفة|قطع|قطعه|علب|علبه|كراتين|كرتونه|طقم|اطقم|لوحات|لوحه|متر)"
QTY_WORDS = {"واحد": 1, "اتنين": 2, "تلاته": 3, "اربعه": 4, "خمسه": 5, "عشره": 10, "عشرين": 20, "خمسين": 50}
REFS = {"الاول": 1, "التاني": 2, "التالت": 3, "ده": 1}
ADD_TRIGGER = r"\b(?:ضيف|ضيفلي|اضف|هاخد|خد|خدلي|اطلب|خليهالي|سجل)\b"
OPENERS = r"^(?:عايز|محتاج|عندكم|بكام|ابعتلي سعر|فيه|مطلوب|نفسي في|ممكن اطلب|ايه سعر|ممكن|ابغي)\s+"
BRANDS = {"السويدي": "السويدي إليكتريك", "النيل": "النيل للكابلات", "شنايدر": "شنايدر إلكتريك", "abb": "ABB",
          "ليجراند": "ليجراند", "سيمنس": "سيمنس", "تيسينو": "بي تيسينو", "الدلتا": "الدلتا للأجهزة الكهربائية",
          "فيليبس": "فيليبس", "اوسرام": "أوسرام", "بوش": "بوش", "ستانلي": "ستانلي", "الهاني": "الهاني"}


def _base(intent, **kw):
    d = {"intent": intent, "query": None, "category": None, "brand": None, "max_price": None,
         "in_stock_only": None, "items": []}
    d.update(kw)
    return d


def _find_brand(m):
    for k, v in BRANDS.items():
        if k in m:
            return v
    return None


def _qty(chunk):
    m = re.match(r"\s*(\d+)\s+(?!مم|امبير|وات|فاز|خط|سم|بوصه)(.*)", chunk)      # leading number = quantity
    if m:
        return int(m.group(1)), m.group(2)
    found = list(re.finditer(r"(?<![\d.])(\d+)\s*" + UNITS + r"\b", chunk))      # "... 5 لفات"
    if found:
        m = found[-1]
        return int(m.group(1)), chunk.replace(m.group(0), " ")
    for w, v in QTY_WORDS.items():
        if re.search(rf"\b{w}\b", chunk):
            return v, re.sub(rf"\b{w}\b", " ", chunk)
    return None, chunk


def _clean_query(s):
    s = re.sub(r"\b(?:من|ماركه|على|الطلب)\b", " ", s)
    s = re.sub(UNITS, " ", s)
    for k in BRANDS:
        s = s.replace(k, " ")
    return re.sub(r"\s+", " ", s).strip()


def rule_parse(message, state="browsing", last_results=None):
    m = normalize(message)
    toks = set(m.split())
    bare = re.fullmatch(r"(?:رقم\s*)?(\d)|(الاول|التاني|التالت)", m)
    if bare and last_results:                       # reply to "which one?" e.g. "التاني" / "رقم 2"
        ref = int(bare.group(1)) if bare.group(1) else REFS[bare.group(2)]
        return _base("add_to_cart", items=[{"ref": ref, "query": None, "brand": None, "qty": None}])
    if state == "awaiting_confirmation" and len(toks) <= 5:
        if toks & NO:
            return _base("decline")
        if toks & YES:
            return _base("confirm")
    if re.search(r"(امسح|الغي|فضي|الغاء|ابدا).*(الطلب|السله|كله|الاول|كل حاجه)", m):
        return _base("clear_cart")
    mm = re.match(r"^(?:شيل|شيلي|احذف|مش عايز)\s+(.+)", m)
    if mm:
        q = _clean_query(mm.group(1))
        return _base("remove_from_cart", items=[{"ref": None, "query": q, "brand": _find_brand(m), "qty": None}])
    if re.search(r"(فيه ايه|ايه اللي|وريني|اعرض|اعرضلي).*(الطلب|السله)|^السله|الاجمالي|الطلب فيه", m):
        return _base("show_cart")
    if re.search(ADD_TRIGGER, m):
        rest = re.sub(ADD_TRIGGER, " ", m)
        rest = re.sub(r"\b(?:عايز|على الطلب)\b", " ", rest).strip()
        if not rest:
            return _base("checkout")
        chunks = re.split(r"\s+و(?=\s*(?:\d|" + "|".join(QTY_WORDS) + r"))", rest)
        items = []
        for ch in chunks:
            q, left = _qty(ch)
            ref = next((v for w, v in REFS.items() if re.search(rf"\b{w}\b", left)), None)
            if ref and len(_clean_query(re.sub("|".join(REFS), " ", left)).split()) <= 1:
                items.append({"ref": ref, "query": None, "brand": None, "qty": q})
            else:
                items.append({"ref": None, "query": _clean_query(left), "brand": _find_brand(ch), "qty": q})
        return _base("add_to_cart", items=items)
    if re.search(r"(اوردر|الطلب|الاوردر)", m) and re.search(r"(اعمل|اكمل|كمل|نكمل|اقفل|انهي|اكد|خلصت)", m):
        return _base("checkout")
    if m in ("خلاص كده", "خلاص"):
        return _base("checkout")
    if toks & {"شكرا", "تسلم", "متشكر"} or re.match(r"^(السلام|اهلا|صباح|مساء|هاي)", m):
        return _base("other")
    # default: product search
    bud = re.search(r"(\d+)\s*جنيه|ميزانيتي\s*(\d+)", m)
    max_price = int(next(g for g in bud.groups() if g)) if bud else None
    q = re.sub(OPENERS, "", m)
    q = re.sub(r"(?:مش عايز اكتر من|في حدود|بحد اقصي|ميزانيتي)\s*\d+\s*(?:جنيه)?", " ", q)
    q = re.sub(r"\d+\s*جنيه|ولازم يكون متوفر|المهم يكون موجود في المخزن|وجاهز للتسليم", " ", q)
    brand = _find_brand(m)
    return _base("search", query=_clean_query(q) or m, brand=brand, max_price=max_price,
                 in_stock_only=True if re.search(r"متوفر|موجود|جاهز", m) else None)
