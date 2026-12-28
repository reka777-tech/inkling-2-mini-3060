# -*- coding: utf-8 -*-
"""E1: качество — 12 проверяемых задач (автосверка) + 8 открытых вопросов (для слепого просмотра).

Запуск: python e1_quality.py <base_url> <tag>
Результат: results/quality_<tag>.json
"""
import json, os, re, sys, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8095"
TAG = sys.argv[2] if len(sys.argv) > 2 else "strata"
TASKS = json.load(open(os.path.join(ROOT, "quality_tasks.json"), encoding="utf-8"))


def chat(prompt, max_tokens=600, timeout=1800):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    m = d["choices"][0].get("message") or {}
    return {"content": (m.get("content") or "").strip(),
            "reasoning": (m.get("reasoning_content") or "")[:300],
            "finish": d["choices"][0].get("finish_reason"),
            "wall": round(time.time() - t0, 2), "timings": d.get("timings") or {}}


def check(task, content):
    if "expect_json" in task:
        want = task["expect_json"]
        txt = content.strip()
        try:
            got = json.loads(txt)
        except Exception:
            m = re.search(r"\{.*\}", txt, re.S)
            got = None
            if m:
                try: got = json.loads(m.group(0))
                except Exception: got = None
        return bool(got == want), json.dumps(got, ensure_ascii=False)[:200] if got is not None else "не JSON"
    m = re.search(task["expect"], content, re.S)
    return bool(m), content[:160].replace("\n", " ")


def main():
    out = {"tag": TAG, "base": BASE, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "tasks": [], "open": []}
    ok = 0
    for t in TASKS["tasks"]:
        r = chat(t["prompt"], 600)
        passed, why = check(t, r["content"])
        ok += int(passed)
        out["tasks"].append({"id": t["id"], "kind": t["kind"], "passed": passed, "why": why,
                             "content": r["content"][:500], "walls": [r["wall"]]})
        print(f"{t['id']} {'OK ' if passed else 'FAIL'} {why[:80]!r}", flush=True)
    for o in TASKS["open"]:
        r = chat(o["prompt"], 600)
        out["open"].append({"id": o["id"], "prompt": o["prompt"], "content": r["content"][:600],
                            "wall": r["wall"]})
        print(f"{o['id']} len={len(r['content'])}", flush=True)
    out["passed"] = ok
    out["total"] = len(TASKS["tasks"])
    json.dump(out, open(os.path.join(RES, f"quality_{TAG}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"TOTAL {ok}/{len(TASKS['tasks'])} -> quality_{TAG}.json", flush=True)


if __name__ == "__main__":
    main()
