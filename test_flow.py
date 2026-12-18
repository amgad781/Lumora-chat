"""Runs a scripted conversation through the Bot (rule-based mode, no GPU) and checks the order JSON.
   python test_flow.py"""
import glob
import json
import os
import shutil
import tempfile

from catalog import Catalog
from chatbot import Bot

orders = tempfile.mkdtemp()
bot = Bot(Catalog.from_csv("data/catalog.csv"), llm=None, orders_dir=orders)
script = [
    "السلام عليكم",
    "عندكم قاطع 16 امبير شنايدر؟",
    "ضيف 5 من الأول",
    "ضيف 3 لفات سلك نحاس 2.5 مم أحمر",
    "عايز أطلب 2 علبة لمبة LED 12 وات ضوء أبيض",
    "ضيف 1 مثقاب مطرقة",
    "عايز أطلب 1000000 مشترك كهرباء 5 بريزة 3 متر",
    "فيه إيه في الطلب؟",
    "شيل المثقاب",
    "عايز أعمل أوردر",
    "لا استنى",
    "ضيف 10 ماسورة pvc 25 مم طول 3 متر",
    "ضيف 3 مشترك كهرباء 5 بريزة",
    "التاني",
    "خلاص كده",
    "أيوه أكد",
]
for msg in script:
    print(f"\nأنت: {msg}\nالبوت: {bot.handle(msg)}")

files = glob.glob(os.path.join(orders, "*.json"))
assert len(files) == 1, files
order = json.load(open(files[0], encoding="utf-8"))
print("\n=== ORDER FILE ===")
print(json.dumps(order, ensure_ascii=False, indent=2))
assert order["total"] == sum(i["line_total"] for i in order["items"])
assert order["items_count"] == len(order["items"]) >= 3
shutil.rmtree(orders)
print("\nOK")
