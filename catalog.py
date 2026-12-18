"""Loads the supplier CSV (same 11 columns as the Excel template) and searches it.
Search = char n-gram TF-IDF + word TF-IDF + number matching (so 2.5 != 1.5) + brand/category boosts.
For a production system swap `_score` for bge-m3 embeddings + pgvector; the interface stays the same."""
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

_DIAC = re.compile(r"[\u064B-\u0652\u0640]")
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
KEYS = ["name", "brand", "cat", "unit", "price", "stock", "code", "moq", "mult", "wh", "img"]


def normalize(text):
    t = str(text).lower().translate(_DIGITS)
    t = _DIAC.sub("", t)
    t = re.sub("[أإآ]", "ا", t).replace("ى", "ي").replace("ة", "ه").replace("×", "x")
    t = re.sub(r"(\d)\s*(?:a|amp)\b", r"\1 امبير", t)
    t = re.sub(r"(\d)\s*(?:w|watt)\b", r"\1 وات", t)
    t = re.sub(r"(\d)\s*mm\b", r"\1 مم", t)
    t = re.sub(r"[^\w\s\.]", " ", t)
    t = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", t)
    t = re.sub(r"\b(?:مللي|ملي|ميليمتر)\b", "مم", t)
    return re.sub(r"\s+", " ", t).strip()


def norm_search(t):
    """normalize + drop the leading definite article, so 'المثقاب' matches 'مثقاب'"""
    return " ".join(w[2:] if (w.startswith("ال") and len(w) > 4) else w for w in normalize(t).split())


def _nums(t):
    return set(re.findall(r"\d+(?:\.\d+)?", t))


class Catalog:
    def __init__(self, products):
        self.products = products
        self.texts = [norm_search(f"{p['name']} {p['brand']} {p['cat']} {p['code']}") for p in products]
        self.names_norm = [norm_search(p["name"]) for p in products]
        self.vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
        self.vw = TfidfVectorizer(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 2), sublinear_tf=True)
        self.mc = self.vc.fit_transform(self.texts)
        self.mw = self.vw.fit_transform(self.texts)

    @classmethod
    def from_csv(cls, path):
        df = pd.read_csv(path, encoding="utf-8-sig")
        df = df.iloc[:, :11]
        df.columns = KEYS
        products = []
        for r in df.to_dict("records"):
            for k in ("wh", "img", "code"):
                r[k] = "" if pd.isna(r[k]) else str(r[k])
            for k in ("price", "stock", "moq", "mult"):
                v = r[k]
                r[k] = 1 if (k in ("moq", "mult") and pd.isna(v)) else (0 if pd.isna(v) else int(round(float(v))))
            products.append(r)
        return cls(products)

    def search(self, query, k=3, category=None, brand=None, in_stock_only=None,
               restrict=None, min_score=0.30):
        """Returns [(product, score)] best first. `restrict` = list of products to search within."""
        q = norm_search(query)
        if not q:
            return []
        qt = re.sub(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", " ", q).strip() or q   # text score ignores bare numbers
        sc = 0.6 * (self.mc @ self.vc.transform([qt]).T).toarray().ravel() \
            + 0.4 * (self.mw @ self.vw.transform([qt]).T).toarray().ravel()
        qn = _nums(q)
        qb = norm_search(brand) if brand else None
        qc = norm_search(category) if category else None
        for i, p in enumerate(self.products):
            if sc[i] < 0.2:      # text barely matches: numbers/brand must not rescue an unrelated product
                continue
            pn = _nums(self.names_norm[i])
            for n in qn:
                sc[i] += 0.15 if n in pn else -0.15
            if qb and qb in norm_search(p["brand"]):
                sc[i] += 0.12
            if qc and qc == norm_search(p["cat"]):
                sc[i] += 0.05
        allowed = None if restrict is None else {id(p) for p in restrict}
        out = []
        for i in np.argsort(-sc):
            p = self.products[i]
            if sc[i] < min_score:
                break
            if allowed is not None and id(p) not in allowed:
                continue
            if in_stock_only and p["stock"] <= 0:
                continue
            out.append((p, float(sc[i])))
            if len(out) >= k:
                break
        return out
