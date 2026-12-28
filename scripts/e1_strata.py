# -*- coding: utf-8 -*-
"""E1: замер Strata SQ-10 (порт 8095). 511-промпт (5 серий, со сбросом кэша nonce'ом) + 16k промпт.

Для каждой серии: свежий запрос (cache miss -> prefill) и сразу повтор (cache hit -> decode).
Метрики берём из ответа: timings.prompt_per_second, timings.predicted_per_second, cache_n, prompt_n.
Результат: results/e1_strata.json
"""
import json, os, sys, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8095"


def chat(prompt, max_tokens=64, timeout=1800):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    d["_wall"] = round(time.time() - t0, 2)
    return d


def short(d):
    t = d.get("timings", {}) or {}
    u = d.get("usage", {}) or {}
    return {"wall": d["_wall"], "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"),
            "prompt_ms": t.get("prompt_ms"), "prompt_tps": t.get("prompt_per_second"),
            "predicted_n": t.get("predicted_n"), "predicted_ms": t.get("predicted_ms"),
            "predicted_tps": t.get("predicted_per_second"), "draft_n": t.get("draft_n"),
            "draft_accepted": t.get("draft_n_accepted"),
            "usage": {k: u.get(k) for k in ("prompt_tokens", "completion_tokens")},
            "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens")}


def main():
    p511 = open(os.path.join(RES, "prompt511.txt"), encoding="utf-8").read()
    p16k = open(os.path.join(RES, "prompt16k.txt"), encoding="utf-8").read()
    out = {"engine": "Strata 0.2.37, Inkling SQ-10, 16k ctx", "base": BASE}
    # прогрев
    out["warmup"] = short(chat(p511, 16))
    runs = []
    for k in range(1, 6):
        p = f"[серия {k}] " + p511
        fresh = short(chat(p, 64))
        cached = short(chat(p, 64))
        runs.append({"k": k, "fresh": fresh, "cached": cached})
        print(k, "fresh prompt_tps", round(fresh["prompt_tps"] or 0, 1), "pred_tps", round(fresh["predicted_tps"] or 0, 1),
              "| cached cache_n", cached["cache_n"], "pred_tps", round(cached["predicted_tps"] or 0, 1), flush=True)
    out["short_runs"] = runs
    p = "[16k] " + p16k
    fresh = short(chat(p, 16, timeout=3600))
    print("16k fresh:", round(fresh["prompt_tps"] or 0, 1), "tok/s prompt, ms", fresh["prompt_ms"], "pred", round(fresh["predicted_tps"] or 0, 1), flush=True)
    cached = short(chat(p, 16, timeout=3600))
    print("16k cached: cache_n", cached["cache_n"], "prompt_ms", cached["prompt_ms"], "pred", round(cached["predicted_tps"] or 0, 1), flush=True)
    out["long16k"] = {"fresh": fresh, "cached": cached}
    suffix = sys.argv[2] if len(sys.argv) > 2 else ""
    fn = "e1_strata" + ("_" + suffix if suffix else "") + ".json"
    json.dump(out, open(os.path.join(RES, fn), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", fn)


if __name__ == "__main__":
    main()
