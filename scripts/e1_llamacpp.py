# -*- coding: utf-8 -*-
"""E1: база llama.cpp b13548 + MoE-cache. Тот же метод, что e1_strata.py:
прогрев, 5 серий по 511-ток. промпту (nonce -> cache miss + повтор), 16k промпт (fresh+cached).
Нестримовый /v1/chat/completions — в ответе есть timings (как у Strata). Результат: results/e1_llamacpp.json
"""
import json, os, subprocess, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
LOG = os.path.join(ROOT, "logs", "e1_llamacpp_server.log")
PORT = 8092
BASE = f"http://127.0.0.1:{PORT}"
CNW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
B48 = "C:/models/llama.cpp/b13548/llama-server.exe"
M = "C:/models/inkling-2-mini/gguf/Inkling-2-Mini-UD-Q4_K_XL.gguf"
MM = "C:/models/inkling-2-mini/gguf/mmproj-F16.gguf"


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
            "predicted_tps": t.get("predicted_per_second"),
            "usage": {k: u.get(k) for k in ("prompt_tokens", "completion_tokens")},
            "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "raw_keys": sorted(t.keys())}


def main():
    p511 = open(os.path.join(RES, "prompt511.txt"), encoding="utf-8").read()
    p16k = open(os.path.join(RES, "prompt16k.txt"), encoding="utf-8").read()
    cmd = [B48, "-m", M, "--mmproj", MM, "-ngl", "99", "-c", "16384", "-fa", "on", "-np", "1",
           "-cmoe", "-ub", "4096", "-b", "4096", "-t", "12", "-tb", "12",
           "--moe-cache-mib", "4480", "--moe-cache-cpu-share", "0.95",
           "--host", "127.0.0.1", "--port", str(PORT)]
    log = open(LOG, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, creationflags=CNW)
    out = {"engine": "llama.cpp b13548 + cmoe 4480/0.95 -t 12 -tb 12, 16k, mmproj (конфиг 018)"}
    try:
        t0 = time.time()
        ready = False
        while time.time() - t0 < 420:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(BASE + "/health", timeout=5) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        ready = True; break
            except Exception:
                time.sleep(1)
        out["load_s"] = round(time.time() - t0, 1)
        if not ready:
            out["error"] = "server not ready"
            print(json.dumps(out, ensure_ascii=False), flush=True)
            return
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
        print("16k fresh:", round(fresh["prompt_tps"] or 0, 1), "prompt_tps", "ms", fresh["prompt_ms"], "pred", round(fresh["predicted_tps"] or 0, 1), flush=True)
        cached = short(chat(p, 16, timeout=3600))
        print("16k cached: cache_n", cached["cache_n"], "prompt_ms", cached["prompt_ms"], "pred", round(cached["predicted_tps"] or 0, 1), flush=True)
        out["long16k"] = {"fresh": fresh, "cached": cached}
    finally:
        try:
            proc.terminate(); proc.wait(timeout=20)
        except Exception:
            try: proc.kill()
            except Exception: pass
        log.close()
    json.dump(out, open(os.path.join(RES, "e1_llamacpp.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved e1_llamacpp.json", flush=True)


if __name__ == "__main__":
    main()
