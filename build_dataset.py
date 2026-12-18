"""Generates (1) the VIRTUAL product catalog data/catalog.csv and (2) the Unsloth training data
data/train.jsonl + data/val.jsonl.  Run:  python build_dataset.py
With your real supplier data you keep catalog.csv from the Excel sheets and generate the training chats
from it (see README, section Real data)."""
import json, os, random, re
import pandas as pd
from prompts import *  # CATS, PLURAL, SYS_*, builders

random.seed(42)

BRAND_SHORT = {"السويدي إليكتريك": "السويدي", "النيل للكابلات": "النيل", "شنايدر إلكتريك": "شنايدر",
               "ABB": "ABB", "ليجراند": "ليجراند", "سيمنس": "سيمنس", "بي تيسينو": "بي تيسينو",
               "الدلتا للأجهزة الكهربائية": "الدلتا", "فيليبس": "فيليبس", "أوسرام": "أوسرام",
               "النيل ليتنج": "النيل ليتنج", "بوش": "بوش", "ستانلي": "ستانلي", "الهاني": "الهاني"}
BR_CODE = {"السويدي إليكتريك": "SWD", "النيل للكابلات": "NIL", "شنايدر إلكتريك": "SCH", "ABB": "ABB",
           "ليجراند": "LEG", "سيمنس": "SIE", "بي تيسينو": "BTC", "الدلتا للأجهزة الكهربائية": "DLT",
           "فيليبس": "PHL", "أوسرام": "OSR", "النيل ليتنج": "NLT", "بوش": "BSH", "ستانلي": "STN", "الهاني": "ELH"}

COL_CODE = {"أحمر": "RED", "أزرق": "BLU", "أسود": "BLK", "أصفر": "YEL", "أخضر": "GRN", "أبيض": "WHT"}
P, seen = [], set()


def rnd(price):
    if price >= 1000: return int(round(price / 10.0) * 10)
    if price >= 100: return int(round(price / 5.0) * 5)
    return int(round(price))


def add(cat, name, brand, unit, price, kinds, spec, color=None, spec_alts=None, code="",
        stock=(10, 300), moq=1, mult=1, wh=None, img=0.5):
    if name in seen: return
    seen.add(name)
    price = rnd(price)
    st = 0 if random.random() < 0.05 else random.randint(*stock)
    wh_txt = ""
    if wh and random.random() < 0.7:
        n = wh
        wp = rnd(price * random.choice([0.93, 0.95, 0.96]))
        wh_txt = f"من {n} {PLURAL[unit]}: {wp} جنيه"
        if random.random() < 0.25:
            n2 = n * 5
            wp2 = rnd(wp * 0.96)
            wh_txt += f" / من {n2} {PLURAL[unit]}: {wp2} جنيه"
    P.append(dict(cat=cat, name=name, brand=brand, unit=unit, price=price, stock=st, code=code,
                  moq=moq, mult=mult, wh=wh_txt, kinds=kinds, spec=spec, color=color,
                  spec_alts=spec_alts or [spec],
                  img=f"https://example.com/images/{code}.jpg" if code and random.random() < img else ""))


# ---------------- أسلاك وكابلات ----------------
wire_base = {1.5: 1350, 2.5: 2200, 4: 3500, 6: 5200, 10: 8600}
for s, base in wire_base.items():
    for col in ["أحمر", "أزرق", "أسود", "أصفر"]:
        for br, f in [("السويدي إليكتريك", 1.0), ("النيل للكابلات", 0.93)]:
            if random.random() < 0.7:
                add("أسلاك وكابلات", f"سلك نحاس معزول {s} مم {col} - لفة 100 متر", br, "لفة 100 متر", base * f,
                    ["سلك نحاس"], f"{s} مم", col, [f"{s} مم", f"{s} مللي", f"{s}"],
                    f"{BR_CODE[br]}-{str(s).replace('.', '')}MM-{COL_CODE[col]}", (5, 80), 1, 1, 10)
for sec, pr in {"2×1.5": 38, "3×1.5": 52, "3×2.5": 82, "3×4": 128, "3×6": 190}.items():
    add("أسلاك وكابلات", f"كابل نحاس فليكس {sec} مم - بالمتر", "السويدي إليكتريك", "متر", pr,
        ["كابل فليكس"], f"{sec} مم", None, [f"{sec} مم", sec], f"SWD-FLX-{sec.replace('×', 'X')}", (100, 1500), 10, 1, 100)
for sec, pr in {"4×16": 520, "4×25": 790, "4×35": 1080}.items():
    add("أسلاك وكابلات", f"كابل أرضي نحاس {sec} مم مسلح - بالمتر", "النيل للكابلات", "متر", pr,
        ["كابل أرضي"], f"{sec} مم", None, [f"{sec} مم", sec], f"NIL-GND-{sec.replace('×', 'X')}", (50, 600), 10, 1, 100)
add("أسلاك وكابلات", "كابل تلفزيون RG6 محوري - لفة 100 متر", "النيل للكابلات", "لفة 100 متر", 1250, ["كابل تلفزيون", "كابل دش"], "RG6", None, ["RG6"], "NIL-RG6-100", (5, 60), 1, 1, 5)
add("أسلاك وكابلات", "كابل إنترنت Cat6 UTP - لفة 100 متر", "النيل للكابلات", "لفة 100 متر", 1850, ["كابل إنترنت", "كابل نت"], "Cat6", None, ["Cat6", "كات 6"], "NIL-CAT6-100", (5, 60), 1, 1, 5)
add("أسلاك وكابلات", "كابل إنترنت Cat5e UTP - لفة 100 متر", "النيل للكابلات", "لفة 100 متر", 1300, ["كابل إنترنت", "كابل نت"], "Cat5e", None, ["Cat5e", "كات 5"], "NIL-CAT5E-100", (5, 60), 1, 1, 5)

# ---------------- قواطع ولوحات ----------------
bf = {"شنايدر إلكتريك": 1.15, "ABB": 1.2, "ليجراند": 1.1, "سيمنس": 1.25}
amp_p = {6: 95, 10: 95, 16: 100, 20: 105, 25: 115, 32: 125, 40: 150, 63: 190}
for poles, mult_, amps in [("1P", 1, [6, 10, 16, 20, 32]), ("2P", 2.1, [16, 25, 32, 40, 63]), ("3P", 3.2, [16, 32, 40, 63])]:
    for a in amps:
        for br, f in bf.items():
            if random.random() < 0.45:
                add("قواطع ولوحات كهربائية", f"قاطع كهربائي ميني بريكر {poles} - {a} أمبير", br, "قطعة", amp_p[a] * mult_ * f,
                    ["قاطع كهربائي", "ميني بريكر"], f"{poles} {a} أمبير", None, [f"{a} أمبير", f"{a}A", f"{a} امبير"],
                    f"{BR_CODE[br]}-MCB{poles}-{a}A", (20, 400), 1, 1, 12)
for typ, a, pr in [("2P", 40, 780), ("2P", 63, 950), ("4P", 63, 1650), ("4P", 40, 1450)]:
    for br in ["شنايدر إلكتريك", "ABB"]:
        add("قواطع ولوحات كهربائية", f"قاطع تيار تسريب أرضي RCCB {typ} - {a} أمبير 30 مللي أمبير", br, "قطعة", pr * bf[br],
            ["قاطع تسريب", "RCCB"], f"{typ} {a} أمبير", None, [f"{a} أمبير", f"{a}A"],
            f"{BR_CODE[br]}-RCCB{typ}-{a}A", (5, 80), 1, 1, 5)
for ways, pr in [(4, 260), (8, 420), (12, 560), (18, 780), (24, 1050)]:
    for br in ["شنايدر إلكتريك", "ليجراند", "ABB"]:
        if random.random() < 0.75:
            add("قواطع ولوحات كهربائية", f"لوحة توزيع بلاستيك {ways} خط تركيب سطحي", br, "لوحة", pr * bf[br],
                ["لوحة توزيع"], f"{ways} خط", None, [f"{ways} خط", f"{ways} فتحة"],
                f"{BR_CODE[br]}-DB{ways}", (5, 60), 1, 1, 5)
for a, pr in [(25, 520), (40, 760), (63, 1150)]:
    add("قواطع ولوحات كهربائية", f"كونتاكتور 3 فاز {a} أمبير ملف 220 فولت", "شنايدر إلكتريك", "قطعة", pr,
        ["كونتاكتور"], f"{a} أمبير", None, [f"{a} أمبير", f"{a}A"], f"SCH-CNT-{a}A", (5, 60), 1, 1, 5)
add("قواطع ولوحات كهربائية", "ريليه حماية جهد 3 فاز", "ABB", "قطعة", 1450, ["ريليه حماية"], "3 فاز", None, ["3 فاز"], "ABB-VPR-3P", (3, 30))

# ---------------- مفاتيح وبرايز ----------------
sw = [("مفتاح فردي 10 أمبير", ["مفتاح فردي"], "فردي", 38), ("مفتاح مزدوج 10 أمبير", ["مفتاح مزدوج"], "مزدوج", 55),
      ("مفتاح ثلاثي 10 أمبير", ["مفتاح ثلاثي"], "ثلاثي", 72), ("مفتاح تبادلي (سلم) 10 أمبير", ["مفتاح تبادلي", "مفتاح سلم"], "تبادلي", 58),
      ("بريزة شوكة 16 أمبير", ["بريزة"], "16 أمبير", 48), ("بريزة شوكة مع أرضي 16 أمبير", ["بريزة أرضي"], "أرضي", 62),
      ("بريزة تكييف 32 أمبير", ["بريزة تكييف"], "32 أمبير", 120), ("بريزة تلفزيون / دش", ["بريزة دش", "بريزة تلفزيون"], "دش", 65),
      ("بريزة إنترنت Cat6", ["بريزة نت", "بريزة إنترنت"], "Cat6", 98), ("زر جرس مع لمبة", ["زر جرس"], "مع لمبة", 52)]
swb = {"شنايدر إلكتريك": 1.5, "ليجراند": 1.4, "بي تيسينو": 1.45, "الدلتا للأجهزة الكهربائية": 0.8}
for nm, kinds, spec, pr in sw:
    for br, f in swb.items():
        for col in ["أبيض", "أسود"]:
            if random.random() < 0.5:
                add("مفاتيح وبرايز", f"{nm} - {col}", br, "قطعة", pr * f, kinds, spec, col, None,
                    f"{BR_CODE[br]}-{sum(map(ord, nm)) % 900 + 100}-{COL_CODE[col]}", (30, 800), random.choice([1, 5, 10]), 1, 50)

# ---------------- إضاءة ----------------
lb = {"فيليبس": 1.2, "أوسرام": 1.25, "النيل ليتنج": 0.85}
for w, pr in [(7, 38), (9, 45), (12, 58), (15, 72), (18, 90), (24, 125)]:
    for br, f in lb.items():
        for tone, tcode in [("أبيض", "6500K"), ("دافئ أصفر", "3000K")]:
            if random.random() < 0.45:
                add("إضاءة ولمبات", f"لمبة LED {w} وات ضوء {tone} - علبة 10 لمبات", br, "علبة", pr * f * 10 * 0.9,
                    ["لمبة LED", "لمبة ليد"], f"{w} وات", tone, [f"{w} وات", f"{w}W"],
                    f"{BR_CODE[br]}-LED{w}-{tcode}", (10, 200), 1, 1, 5)
for w, pr in [(5, 32), (7, 40), (12, 62)]:
    for br in ["فيليبس", "النيل ليتنج"]:
        add("إضاءة ولمبات", f"سبوت LED غاطس {w} وات ضوء أبيض - علبة 10 قطع", br, "علبة", pr * 10 * lb[br] * 0.9,
            ["سبوت LED", "سبوت غاطس"], f"{w} وات", "أبيض", [f"{w} وات", f"{w}W"], f"{BR_CODE[br]}-SPT{w}", (10, 150), 1, 1, 5)
for w, pr in [(30, 210), (50, 320), (100, 560), (200, 1050)]:
    for br in ["فيليبس", "أوسرام", "النيل ليتنج"]:
        if random.random() < 0.6:
            add("إضاءة ولمبات", f"كشاف LED خارجي {w} وات مقاوم للماء IP65", br, "قطعة", pr * lb[br],
                ["كشاف LED", "كشاف خارجي"], f"{w} وات", None, [f"{w} وات", f"{w}W"], f"{BR_CODE[br]}-FLD{w}", (10, 120), 1, 1, 10)
for w, pr in [(24, 280), (40, 390), (48, 450)]:
    for br in ["فيليبس", "النيل ليتنج"]:
        add("إضاءة ولمبات", f"لوح LED مربع 60×60 سم {w} وات ضوء أبيض", br, "قطعة", pr * lb[br],
            ["لوح LED", "بانيل ليد"], f"{w} وات", "أبيض", [f"{w} وات", f"{w}W"], f"{BR_CODE[br]}-PNL{w}", (10, 100), 1, 1, 10)
add("إضاءة ولمبات", "شريط LED مرن 12 فولت 5 متر ضوء أبيض", "النيل ليتنج", "قطعة", 160, ["شريط LED", "شريط ليد"], "5 متر", "أبيض", ["5 متر"], "NLT-STRIP5", (20, 200), 1, 1, 10)
add("إضاءة ولمبات", "كشاف طوارئ LED قابل للشحن", "فيليبس", "قطعة", 380, ["كشاف طوارئ"], "قابل للشحن", None, ["قابل للشحن"], "PHL-EMG", (10, 80))

# ---------------- خراطيم ومواسير ----------------
for d, pr in [(16, 520), (20, 640), (25, 880)]:
    add("خراطيم ومواسير كهرباء", f"خرطوم كهرباء مرن PVC {d} مم - لفة 100 متر", "الهاني", "لفة 100 متر", pr,
        ["خرطوم كهرباء"], f"{d} مم", None, [f"{d} مم", f"{d}"], f"ELH-HOSE{d}", (10, 100), 1, 1, 10)
for d, pr in [(20, 24), (25, 34), (32, 52), (40, 75)]:
    add("خراطيم ومواسير كهرباء", f"ماسورة PVC كهرباء {d} مم - طول 3 متر", "الهاني", "قطعة", pr,
        ["ماسورة PVC", "ماسورة كهرباء"], f"{d} مم", None, [f"{d} مم", f"{d}"], f"ELH-PVC{d}", (100, 1500), 10, 1, 100)
    add("خراطيم ومواسير كهرباء", f"ماسورة PVC كهرباء {d} مم - كرتونة 50 ماسورة", "الهاني", "كرتونة", pr * 50 * 0.9,
        ["ماسورة PVC", "ماسورة كهرباء"], f"{d} مم", None, [f"{d} مم", f"{d}"], f"ELH-PVC{d}-CTN", (5, 40), 1, 1, 5)
for sz, pr in [("8×8", 9), ("10×10", 13), ("15×15", 24), ("20×20", 48)]:
    add("خراطيم ومواسير كهرباء", f"علبة تفريع بلاستيك {sz} سم", "الهاني", "قطعة", pr, ["علبة تفريع"], f"{sz} سم", None, [f"{sz} سم", sz], f"ELH-JB{sz.replace('×', 'X')}", (100, 1000), 10, 1, 100)
add("خراطيم ومواسير كهرباء", "ماسورة جلفانيزد سلك كهرباء 3/4 بوصة - طول 3 متر", "الهاني", "قطعة", 145, ["ماسورة جلفانيزد"], "3/4 بوصة", None, ["3/4 بوصة"], "ELH-GI34", (20, 300), 5)
add("خراطيم ومواسير كهرباء", "علبة كهرباء بلاستيك للمفاتيح - كرتونة 100 علبة", "الهاني", "كرتونة", 420, ["علبة مفاتيح", "علبة كهرباء"], "100 علبة", None, ["100 علبة"], "ELH-SWBOX", (5, 40))

# ---------------- مستلزمات تركيب ----------------
for col, pr in [("أسود", 180), ("أحمر", 190), ("أزرق", 190), ("أخضر", 190)]:
    for br in ["فيليبس", "الهاني"] if False else ["الهاني", "ستانلي"]:
        add("مستلزمات تركيب وتوصيل", f"شريط لاصق عازل {col} - علبة 10 رول", br, "علبة", pr * (1.3 if br == "ستانلي" else 1),
            ["شريط عازل", "شريط لاصق"], "10 رول", col, ["10 رول"], f"{BR_CODE[br]}-TAPE-{COL_CODE[col]}", (20, 200), 1, 1, 5)
for n, pr in [(2, 170), (3, 220), (5, 310)]:
    add("مستلزمات تركيب وتوصيل", f"وصلات سريعة واجو {n} فتحة - علبة 50 قطعة", "الهاني", "علبة", pr, ["وصلة واجو", "وصلات سريعة"], f"{n} فتحة", None, [f"{n} فتحة"], f"ELH-WAGO{n}", (20, 150), 1, 1, 10)
for d, pr in [(6, 60), (8, 70), (10, 85), (14, 110)]:
    add("مستلزمات تركيب وتوصيل", f"كلبسات تثبيت أسلاك {d} مم - علبة 100 قطعة", "الهاني", "علبة", pr, ["كلبسات", "كلبس تثبيت"], f"{d} مم", None, [f"{d} مم", f"{d}"], f"ELH-CLIP{d}", (50, 400), 1, 1, 10)
for L, pr in [(20, 55), (30, 85), (40, 120)]:
    add("مستلزمات تركيب وتوصيل", f"أبزيم بلاستيك ربط كابلات {L} سم - علبة 100 قطعة", "الهاني", "علبة", pr, ["أبزيم", "ترباط بلاستيك"], f"{L} سم", None, [f"{L} سم"], f"ELH-TIE{L}", (50, 400), 1, 1, 10)
for sz, pr in [(16, 380), (25, 520), (35, 760)]:
    add("مستلزمات تركيب وتوصيل", f"أطراف نحاس للكابلات (كابل لج) {sz} مم - علبة 50 قطعة", "الهاني", "علبة", pr, ["كابل لج", "أطراف نحاس"], f"{sz} مم", None, [f"{sz} مم", f"{sz}"], f"ELH-LUG{sz}", (10, 100), 1, 1, 5)
add("مستلزمات تركيب وتوصيل", "طقم مواسير حرارية (شرنك) ملونة 5 مقاسات", "الهاني", "طقم", 135, ["مواسير حرارية", "شرنك"], "5 مقاسات", "ملون", ["5 مقاسات"], "ELH-SHRINK", (10, 100))
add("مستلزمات تركيب وتوصيل", "طقم مسامير وراولات تثبيت 200 قطعة", "ستانلي", "طقم", 210, ["مسامير وراولات", "راولبلج"], "200 قطعة", None, ["200 قطعة"], "STN-ANCHOR200", (10, 100))

# ---------------- أدوات ومعدات ----------------
add("أدوات ومعدات كهربائية", "مفك فاحص جهد 220 فولت", "ستانلي", "قطعة", 25, ["مفك فاحص", "فاز تستر"], "220 فولت", None, ["220 فولت"], "STN-TEST", (50, 400), 5, 1, 24)
add("أدوات ومعدات كهربائية", "جهاز قياس رقمي ملتيميتر DT830", "الهاني", "قطعة", 280, ["ملتيميتر", "جهاز قياس"], "DT830", None, ["DT830"], "ELH-DT830", (10, 80))
add("أدوات ومعدات كهربائية", "جهاز قياس رقمي كلامب ميتر 600 أمبير", "الهاني", "قطعة", 1150, ["كلامب ميتر"], "600 أمبير", None, ["600 أمبير"], "ELH-CLAMP600", (5, 40))
add("أدوات ومعدات كهربائية", "كماشة كهربائي معزولة 8 بوصة", "ستانلي", "قطعة", 210, ["كماشة معزولة", "كماشة"], "8 بوصة", None, ["8 بوصة"], "STN-PLR8", (10, 100))
add("أدوات ومعدات كهربائية", "قصافة أسلاك ومقشر كابلات", "ستانلي", "قطعة", 185, ["مقشر أسلاك", "قصافة"], "أوتوماتيك", None, ["أوتوماتيك"], "STN-STRIP", (10, 100))
add("أدوات ومعدات كهربائية", "طقم مفكات معزولة 7 قطع", "ستانلي", "طقم", 520, ["طقم مفكات"], "7 قطع", None, ["7 قطع"], "STN-SD7", (10, 60))
add("أدوات ومعدات كهربائية", "مثقاب كهربائي 13 مم 600 وات", "بوش", "قطعة", 1650, ["مثقاب", "دريل"], "13 مم 600 وات", None, ["13 مم", "600 وات"], "BSH-DRL600", (3, 30))
add("أدوات ومعدات كهربائية", "مثقاب مطرقة 20 مم 800 وات SDS", "بوش", "قطعة", 3250, ["مثقاب مطرقة", "دريل هيلتي"], "20 مم 800 وات", None, ["20 مم", "800 وات"], "BSH-SDS800", (3, 20))
add("أدوات ومعدات كهربائية", "طقم بريمات خرسانة 5 مقاسات", "بوش", "طقم", 240, ["بريمات خرسانة"], "5 مقاسات", None, ["5 مقاسات"], "BSH-BITS5", (10, 80))
add("أدوات ومعدات كهربائية", "مكواة لحام كهرباء 60 وات", "الهاني", "قطعة", 120, ["مكواة لحام"], "60 وات", None, ["60 وات"], "ELH-SOLD60", (10, 80))

# ---------------- أخرى ----------------
for n, m, pr in [(4, 3, 150), (5, 3, 185), (6, 5, 290), (5, 5, 240)]:
    add("أخرى", f"مشترك كهرباء {n} بريزة بسلك {m} متر مع فيوز", "الدلتا للأجهزة الكهربائية", "قطعة", pr, ["مشترك كهرباء", "مشترك"], f"{n} بريزة {m} متر", None, [f"{n} بريزة", f"{m} متر"], f"DLT-EXT{n}-{m}", (20, 300), 1, 1, 12)
add("أخرى", "جرس باب كهرباء 220 فولت", "الدلتا للأجهزة الكهربائية", "قطعة", 95, ["جرس باب"], "220 فولت", None, ["220 فولت"], "DLT-BELL", (20, 200), 5)
add("أخرى", "حساس حركة للإضاءة 180 درجة", "الدلتا للأجهزة الكهربائية", "قطعة", 150, ["حساس حركة"], "180 درجة", None, ["180 درجة"], "DLT-PIR180", (15, 150), 1, 1, 10)
add("أخرى", "تايمر رقمي للتحكم في الإضاءة 24 ساعة", "الدلتا للأجهزة الكهربائية", "قطعة", 320, ["تايمر"], "24 ساعة", None, ["24 ساعة"], "DLT-TIMER", (10, 80))
for va, pr in [(1000, 1450), (2000, 2300), (3000, 3600)]:
    add("أخرى", f"منظم جهد (ستابلايزر) {va} فولت أمبير", "الدلتا للأجهزة الكهربائية", "قطعة", pr, ["منظم جهد", "ستابلايزر"], f"{va} فولت أمبير", None, [f"{va} فولت أمبير", f"{va}VA"], f"DLT-STB{va}", (5, 40))
add("أخرى", "مروحة شفاط حمام 4 بوصة", "الدلتا للأجهزة الكهربائية", "قطعة", 260, ["مروحة شفاط", "شفاط حمام"], "4 بوصة", None, ["4 بوصة"], "DLT-FAN4", (10, 60))



# =====================================================================
#  OUTPUT 1: catalog CSV (same 11 columns as the supplier Excel template)
# =====================================================================
assert len(P) <= 300, len(P)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(OUT, exist_ok=True)
HEADERS = ["اسم الصنف والمواصفات *", "الماركة / المصنع *", "التصنيف / الفئة *", "وحدة البيع *",
           "سعر البيع للوحدة (جنيه) *", "الكمية المتاحة بالمخزن *", "كود المصنع / الموديل",
           "أقل كمية للطلب (MOQ)", "مضاعفات الكمية / العبوة", "أسعار الكميات / الجملة (اختياري)",
           "رابط صورة المنتج (اختياري)"]
pd.DataFrame([[p["name"], p["brand"], p["cat"], p["unit"], p["price"], p["stock"], p["code"],
               p["moq"], p["mult"], p["wh"], p["img"]] for p in P], columns=HEADERS) \
    .to_csv(os.path.join(OUT, "catalog.csv"), index=False, encoding="utf-8-sig")
print("products:", len(P))

# =====================================================================
#  OUTPUT 2: Unsloth chat datasets  (two tasks: PARSE and ANSWER)
# =====================================================================
OPEN_Q = ["عايز", "محتاج", "عندكم", "بكام", "ابعتلي سعر", "فيه", "مطلوب", "نفسي في", "ممكن أطلب", "إيه سعر"]
BUD = ["مش عايز أكتر من {n} جنيه", "في حدود {n} جنيه", "ميزانيتي {n}", "بحد أقصى {n} جنيه"]
STOCKQ = ["ولازم يكون متوفر", "المهم يكون موجود في المخزن", "وجاهز للتسليم"]
OPEN_ADD = ["ضيف", "ضيفلي", "هاخد", "عايز أطلب", "أطلب", "خليهالي", "ضيف على الطلب", "سجل عندك"]
REF_WORD = {1: "الأول", 2: "التاني", 3: "التالت"}
QTY_CHOICES = [1, 2, 3, 5, 10, 20, 50]
QTY_WORDS = {1: "واحد", 2: "اتنين", 3: "تلاتة", 5: "خمسة", 10: "عشرة", 20: "عشرين"}


def nice_budget(price):
    v = price * random.choice([1.1, 1.2, 1.35])
    step = 10 if v < 200 else 50 if v < 2000 else 100
    return int(round(v / step) * step)


def phrase(p, with_brand):
    kind, spec = random.choice(p["kinds"]), random.choice(p["spec_alts"])
    parts, col, brand = [kind, spec], None, None
    if p["color"] and random.random() < 0.85:
        parts.append(p["color"]); col = p["color"]
    if with_brand:
        parts.append(random.choice(["من ", "ماركة "]) + BRAND_SHORT[p["brand"]]); brand = p["brand"]
    return " ".join(parts), " ".join(x for x in [p["kinds"][0], spec, col] if x), brand


def make_msg(p, with_brand, budget, stockq):
    x, q, brand = phrase(p, with_brand)
    op = random.choice(OPEN_Q)
    msg = f"{op} {x}" + ("؟" if op in ("عندكم", "بكام", "فيه", "إيه سعر") else "")
    if budget: msg += " " + random.choice(BUD).format(n=budget)
    if stockq: msg += " " + random.choice(STOCKQ)
    return msg, q, brand


def qty_text(q, unit, with_unit=True):
    n = QTY_WORDS[q] if (q in QTY_WORDS and random.random() < 0.2) else str(q)
    if not with_unit:
        return n
    return f"{n} {PLURAL[unit] if q > 1 else unit}"


def parse_out(intent, **kw):
    d = {"intent": intent, "query": None, "category": None, "brand": None, "max_price": None,
         "in_stock_only": None, "items": []}
    d.update(kw)
    return json.dumps(d, ensure_ascii=False)


def item(ref=None, query=None, brand=None, qty=None):
    return {"ref": ref, "query": query, "brand": brand, "qty": qty}


def rand_cart(min_n=0):
    n = random.choice([0, 0, 1, 2]) if min_n == 0 else random.choice([1, 2])
    return [(p, random.choice([1, 2, 5, 10])) for p in random.sample(P, n)]


def rand_last(must=None):
    n = random.choice([0, 2, 3]) if must is None else random.choice([2, 3])
    last = random.sample(P, n) if n else []
    if must is not None:
        last = [must] + [q for q in last if q is not must][: n - 1]
        random.shuffle(last)
    return last


idx = list(range(len(P)))
random.shuffle(idx)
val_ids = set(idx[: max(1, len(P) // 10)])
train, val = [], []


def put(key, msgs, by_product=True):
    is_val = (key in val_ids) if by_product else (key % 10 == 0)
    (val if is_val else train).append({"messages": msgs})


def put_parse(key, message, state, cart, last, out, by_product=True):
    put(key, [{"role": "system", "content": SYS_PARSE},
              {"role": "user", "content": build_parse_user(message, state, cart, last)},
              {"role": "assistant", "content": out}], by_product)


def put_answer(key, message, products, reply, by_product=True):
    put(key, [{"role": "system", "content": SYS_ANSWER},
              {"role": "user", "content": build_answer_user(message, products)},
              {"role": "assistant", "content": reply}], by_product)


def sim_retrieve(p, n):
    same = [q for q in P if q["name"] != p["name"] and q["kinds"][0] == p["kinds"][0]]
    random.shuffle(same)
    return [p] + same[: n - 1]


for pid, p in enumerate(P):
    # --- PARSE: search -------------------------------------------------
    for _ in range(2):
        bud = nice_budget(p["price"]) if random.random() < 0.3 else None
        sq = random.random() < 0.2
        msg, q, brand = make_msg(p, random.random() < 0.4, bud, sq)
        state = "awaiting_confirmation" if random.random() < 0.1 else "browsing"
        cart = rand_cart(1 if state == "awaiting_confirmation" else 0)
        put_parse(pid, msg, state, cart, rand_last(),
                  parse_out("search", query=q, category=p["cat"], brand=brand, max_price=bud,
                            in_stock_only=True if sq else None))
    # --- PARSE: add to cart by description ------------------------------
    for _ in range(2):
        qty = random.choice(QTY_CHOICES)
        x, q, brand = phrase(p, random.random() < 0.3)
        msg = f"{random.choice(OPEN_ADD)} {qty_text(qty, p['unit'])} {x}"
        put_parse(pid, msg, "browsing", rand_cart(), rand_last(),
                  parse_out("add_to_cart", items=[item(None, q, brand, qty)]))
    # --- PARSE: add by reference to a shown list OR several items --------
    if random.random() < 0.5:
        last = rand_last(must=p)
        ref = last.index(p) + 1
        qty = random.choice([None, None, 1, 2, 3, 5, 10])
        rw = REF_WORD[ref] if not (len(last) == 1) else "ده"
        if qty is None and random.random() < 0.4 and len(last) > 1:   # bare answer to "which one?"
            msg = random.choice(["{r}", "رقم {n}", "{n}"]).format(r=rw, n=ref)
        else:
            form = random.choice(["{o} {r}", "{o} {r} {q}", "{o} {q} من {r}"]) if qty else "{o} {r}"
            msg = form.format(o=random.choice(OPEN_ADD), r=rw, q=qty_text(qty, p["unit"], False) if qty else "")
        put_parse(pid, msg, "browsing", rand_cart(), last,
                  parse_out("add_to_cart", items=[item(ref, None, None, qty)]))
    else:
        p2 = random.choice([q for q in P if q is not p])
        q1, q2 = random.choice(QTY_CHOICES), random.choice(QTY_CHOICES)
        x1, qq1, b1 = phrase(p, False)
        x2, qq2, b2 = phrase(p2, False)
        msg = f"{random.choice(OPEN_ADD)} {qty_text(q1, p['unit'])} {x1} و{qty_text(q2, p2['unit'])} {x2}"
        put_parse(pid, msg, "browsing", rand_cart(), rand_last(),
                  parse_out("add_to_cart", items=[item(None, qq1, b1, q1), item(None, qq2, b2, q2)]))
    # --- PARSE: remove from cart ----------------------------------------
    if random.random() < 0.5:
        x, q, brand = phrase(p, False)
        cart = [(p, random.choice([1, 2, 5]))] + [(c, k) for c, k in rand_cart() if c is not p]
        put_parse(pid, f"{random.choice(['شيل', 'احذف', 'شيلي', 'مش عايز'])} {x}", "browsing", cart, rand_last(),
                  parse_out("remove_from_cart", items=[item(None, q, brand, None)]))
    # --- ANSWER: retrieved products -> reply -----------------------------
    for _ in range(2):
        bud = nice_budget(p["price"]) if random.random() < 0.2 else None
        msg, _, _ = make_msg(p, random.random() < 0.3, bud, False)
        ret = sim_retrieve(p, random.choice([1, 2, 3]))
        random.shuffle(ret)
        put_answer(pid, msg, ret, reference_answer(ret, bud, p))

# --- generic intents (no product needed) ----------------------------------
CHECKOUT = ["عايز أعمل أوردر", "خلاص كده كمل الطلب", "نكمل الطلب", "أنا خلصت، أكد الأوردر", "عايز أقفل الطلب",
            "تمام كده، يلا نأكد الطلب", "اعمللي الأوردر", "خلاص كده", "كمل الأوردر", "عايز أنهي الطلب"]
SHOW = ["فيه إيه في الطلب؟", "وريني السلة", "إيه اللي طلبته لحد دلوقتي؟", "اعرض الطلب", "كام الإجمالي؟", "الطلب فيه إيه"]
CLEAR = ["امسح الطلب كله", "الغي الطلب", "فضي السلة", "ابدأ من الأول", "امسح كل حاجة"]
CONFIRM = ["أيوه أكد", "تمام أكد الطلب", "ماشي", "أكيد", "أيوه", "اه كده تمام", "اوكي أكد", "موافق", "أيوه كمل"]
DECLINE = ["لا استنى", "لأ عايز أعدل", "لا مش كده", "استنى هغير حاجة", "لا مش عايز أكمل دلوقتي", "لأ استنى"]
GREET = ["السلام عليكم", "أهلاً", "صباح الخير", "مساء الخير", "هاي"]
THANKS = ["شكراً", "تسلم", "متشكر جداً", "شكراً ليك"]
AMBIG_YES = ["أيوه", "تمام", "ماشي", "أكيد", "اوكي"]
OFFTOPIC = ["مين أحسن لاعب في العالم؟", "اكتبلي قصيدة عن الحب", "إزاي أعمل كشري؟", "الجو عامل إيه النهارده؟",
            "ممكن تحلل لي مباراة امبارح؟"]
NOMATCH = ["عايز فرن كهرباء بلت إن", "عندكم غسالة أطباق؟", "محتاج كابل فايبر أوبتيك 2 كيلو", "بكام تلاجة 16 قدم",
           "عايز خلاط كهربائي ماركة معينة", "عندكم ألواح طاقة شمسية 550 وات؟", "محتاج إنفرتر 5 كيلو وات"]
k = 0
for msgs, intent, state, need_cart in [(CHECKOUT, "checkout", "browsing", False), (SHOW, "show_cart", "browsing", False),
                                       (CLEAR, "clear_cart", "browsing", False), (CONFIRM, "confirm", "awaiting_confirmation", True),
                                       (DECLINE, "decline", "awaiting_confirmation", True)]:
    for m in msgs * 4:
        k += 1
        put_parse(k, m, state, rand_cart(1 if need_cart else 0), rand_last(), parse_out(intent), by_product=False)
for m in (GREET + THANKS + OFFTOPIC) * 4:
    k += 1
    st = random.choice(["browsing", "browsing", "awaiting_confirmation"])
    put_parse(k, m, st, rand_cart(1 if st == "awaiting_confirmation" else 0), rand_last(), parse_out("other"), by_product=False)
for m in AMBIG_YES * 6:          # "أيوه/تمام" while browsing is NOT a confirmation
    k += 1
    put_parse(k, m, "browsing", rand_cart(), rand_last(), parse_out("other"), by_product=False)
for m in NOMATCH * 4:            # unknown products are still a search
    k += 1
    put_parse(k, m, "browsing", rand_cart(), rand_last(),
              parse_out("search", query=re.sub(r"^(عايز|عندكم|محتاج|بكام)\s*", "", m).strip(" ؟"), category=None), by_product=False)
    put_answer(k, m, [], reference_answer([]), by_product=False)
for m in OFFTOPIC * 5:
    k += 1; put_answer(k, m, [], OFF_REPLY, by_product=False)
for m in GREET * 4:
    k += 1; put_answer(k, m, [], GREET_REPLY, by_product=False)
for m in THANKS * 4:
    k += 1; put_answer(k, m, [], THANKS_REPLY, by_product=False)

random.shuffle(train); random.shuffle(val)
for name, data in [("train", train), ("val", val)]:
    with open(os.path.join(OUT, f"{name}.jsonl"), "w", encoding="utf-8") as f:
        for ex in data:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
n_parse = sum(1 for e in train if e["messages"][0]["content"] == SYS_PARSE)
print(f"train={len(train)} (parse={n_parse}, answer={len(train) - n_parse})  val={len(val)}")
