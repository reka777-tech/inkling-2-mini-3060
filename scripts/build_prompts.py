# -*- coding: utf-8 -*-
"""Строит prompt511.txt и prompt16k.txt через /tokenize работающего сервера (Strata 8095 или llama.cpp 8092)."""
import json, os, sys, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8095"


def count(text):
    req = urllib.request.Request(BASE + "/tokenize", data=json.dumps({"content": text}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        return len(json.loads(r.read())["tokens"])


def make_text(n_chars):
    out, i, tot = [], 1, 0
    while tot < n_chars:
        s = f"Запись {i:04d}: заказ №{i*7%100000:05d}, сумма {i*137%100000} руб., склад {i%12+1}.\n"
        out.append(s); tot += len(s); i += 1
    return "".join(out)[:n_chars]


def build(target):
    lo, hi = int(target * 1.2), int(target * 4.0)
    best = make_text(lo)
    while lo < hi:
        mid = (lo + hi) // 2
        n = count(make_text(mid))
        if n <= target:
            best = make_text(mid); lo = mid + 1
        else:
            hi = mid - 1
    return best, count(best)


for name, tgt in (("prompt511", 512), ("prompt16k", 16000)):
    text, n = build(tgt)
    p = os.path.join(RES, name + ".txt")
    open(p, "w", encoding="utf-8").write(text)
    print(name, "tokens", n, "chars", len(text), "->", p)
