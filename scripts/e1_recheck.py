# -*- coding: utf-8 -*-
"""E1 re-check (28.12.2026): свежие nonce для обоих движков.

Цель — закрыть замечание аудита 22.12: замер Strata + DFlash2 шёл на кэш-хите
(nonce'ы совпали с прогоном без драфтера). Здесь каждый запрос получает
уникальный nonce (uuid4), т.е. prefill считается с нуля; проверяем, что
cache_n == 0 (или prompt_n == usage.prompt_tokens).

Запуск: python e1_recheck.py <base_url> <suffix>
  suffix = strata_draft | llamacpp
Результат: results/e1_recheck_<suffix>.json
"""
import json, os, sys, time, urllib.request, uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8095"
SUFFIX = sys.argv[2] if len(sys.argv) > 2 else "strata"
RUNS = int(sys.argv[3]) if len(sys.argv) > 3 else 3


def chat(prompt, max_tokens=64, timeout=3600):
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
    out = {"engine": SUFFIX, "base": BASE, "date": time.strftime("%Y-%m-%d %H:%M:%S"),
           "protocol": "fresh uuid4 nonce перед каждым запросом; 3 коротких (64 ток) + 3 длинных (16 ток)"}
    # прогрев (не в зачёт), свежий nonce
    out["warmup"] = short(chat(f"[warmup {uuid.uuid4().hex[:8]}] " + p511, 16))
    runs = []
    for k in range(1, RUNS + 1):
        nonce = uuid.uuid4().hex[:8]
        p = f"[fresh {nonce}] " + p511
        r = short(chat(p, 64))
        runs.append({"k": k, "nonce": nonce, **r})
        print(k, "short fresh:", "prompt_tps", round(r["prompt_tps"] or 0, 1),
              "pred_tps", round(r["predicted_tps"] or 0, 1), "cache_n", r["cache_n"],
              "draft", r["draft_n"], "/", r["draft_accepted"], flush=True)
    out["short_runs"] = runs
    lr = []
    for k in range(1, RUNS + 1):
        nonce = uuid.uuid4().hex[:8]
        p = f"[fresh16k {nonce}] " + p16k
        r = short(chat(p, 16, timeout=3600))
        lr.append({"k": k, "nonce": nonce, **r})
        print(k, "16k fresh:", "prompt_tps", round(r["prompt_tps"] or 0, 1),
              "prompt_ms", r["prompt_ms"], "pred_tps", round(r["predicted_tps"] or 0, 1),
              "cache_n", r["cache_n"], "draft", r["draft_n"], "/", r["draft_accepted"], flush=True)
    out["long16k"] = lr
    fn = f"e1_recheck_{SUFFIX}.json"
    json.dump(out, open(os.path.join(RES, fn), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", fn, flush=True)


if __name__ == "__main__":
    main()
