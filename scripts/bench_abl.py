# -*- coding: utf-8 -*-
"""Abliterated Inkling 2 Mini — чистый замер скорости против базы (28.12.2026).

Закрывает хвост отчёта 26.12: тогда замер шёл под давлением RAM (<18 ГБ свободно
→ единицы ток/с). Теперь свободной RAM ≥18 ГБ, один сервер за раз, один и тот же
конфиг b13548 + MoE-cache, свежий nonce uuid4 на каждый запрос.

Запуск: python bench_abl.py base|abl
  base — Inkling-2-Mini-UD-Q4_K_XL.gguf + mmproj (конфиг 018)
  abl  — Inkling-2-Mini-OBLITERATED-v2e-IQ4_NL.gguf + официальный chat_template
Результат: results/bench_<kind>.json (рядом со скриптом)
"""
import json, os, subprocess, sys, time, urllib.request, uuid

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
LOG = os.path.join(HERE, "logs")
os.makedirs(RES, exist_ok=True)
os.makedirs(LOG, exist_ok=True)

PORT = 8093
BASE = f"http://127.0.0.1:{PORT}"
B48 = "C:/models/llama.cpp/b13548/llama-server.exe"
M_BASE = "C:/models/inkling-2-mini/gguf/Inkling-2-Mini-UD-Q4_K_XL.gguf"
MM_BASE = "C:/models/inkling-2-mini/gguf/mmproj-F16.gguf"
M_ABL = "D:/models/inkling-abliterated/Inkling-2-Mini-OBLITERATED-v2e-IQ4_NL.gguf"
TMPL = "C:/models/inkling-2-mini/official/chat_template.jinja"
PROMPTS = "C:/Users/MAG/Hermes_projects/mozg/strata/results"
CNW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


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
            "predicted_tps": t.get("predicted_per_second"),
            "usage": {k: u.get(k) for k in ("prompt_tokens", "completion_tokens")},
            "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens")}


def main():
    kind = sys.argv[1] if len(sys.argv) > 1 else "base"
    runs_n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    p511 = open(os.path.join(PROMPTS, "prompt511.txt"), encoding="utf-8").read()
    p16k = open(os.path.join(PROMPTS, "prompt16k.txt"), encoding="utf-8").read()
    cmd = [B48, "-m", M_BASE if kind == "base" else M_ABL,
           "-ngl", "99", "-c", "16384", "-fa", "on", "-np", "1",
           "-cmoe", "-ub", "4096", "-b", "4096", "-t", "12", "-tb", "12",
           "--moe-cache-mib", "4480", "--moe-cache-cpu-share", "0.95",
           "--host", "127.0.0.1", "--port", str(PORT)]
    if kind == "base":
        cmd += ["--mmproj", MM_BASE]
    else:
        cmd += ["--jinja", "--chat-template-file", TMPL]
    log = open(os.path.join(LOG, f"bench_{kind}_server.log"), "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, creationflags=CNW)
    out = {"kind": kind, "config": "b13548 + cmoe 4480/0.95 -t 12 -tb 12, 16k, fresh uuid4 nonce",
           "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        t0 = time.time()
        ready = False
        while time.time() - t0 < 420:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(BASE + "/health", timeout=5) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        ready = True
                        break
            except Exception:
                time.sleep(1)
        out["load_s"] = round(time.time() - t0, 1)
        if not ready:
            out["error"] = "server not ready"
            print(json.dumps(out, ensure_ascii=False), flush=True)
            return
        out["warmup"] = short(chat(f"[warmup {uuid.uuid4().hex[:8]}] " + p511, 16))
        runs = []
        for k in range(1, runs_n + 1):
            nonce = uuid.uuid4().hex[:8]
            r = short(chat(f"[fresh {nonce}] " + p511, 64))
            runs.append({"k": k, "nonce": nonce, **r})
            print(k, "short:", "prompt_tps", round(r["prompt_tps"] or 0, 1),
                  "pred_tps", round(r["predicted_tps"] or 0, 1), "cache_n", r["cache_n"], flush=True)
        out["short_runs"] = runs
        lr = []
        for k in range(1, runs_n + 1):
            nonce = uuid.uuid4().hex[:8]
            r = short(chat(f"[fresh16k {nonce}] " + p16k, 16))
            lr.append({"k": k, "nonce": nonce, **r})
            print(k, "16k:", "prompt_tps", round(r["prompt_tps"] or 0, 1),
                  "prompt_ms", r["prompt_ms"], "pred_tps", round(r["predicted_tps"] or 0, 1),
                  "cache_n", r["cache_n"], flush=True)
        out["long16k"] = lr
    finally:
        try:
            proc.terminate(); proc.wait(timeout=20)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        log.close()
    fn = f"bench_{kind}.json"
    json.dump(out, open(os.path.join(RES, fn), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", fn, flush=True)


if __name__ == "__main__":
    main()
