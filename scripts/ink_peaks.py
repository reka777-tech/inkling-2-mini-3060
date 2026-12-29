# -*- coding: utf-8 -*-
"""Пик VRAM/RAM на 16k-промпте (конфиг 018) — отдельно, с замером до/после."""
import json, os, subprocess, threading, time, urllib.request, uuid

try:
    import psutil
except ImportError:
    psutil = None
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "results", "peaks_run.json")
PORT = 8092
BASE = f"http://127.0.0.1:{PORT}"
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(path, payload, timeout=1800):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with op.open(req, timeout=timeout) as r:
        return json.loads(r.read())


def vram():
    o = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
    return int(o.strip().splitlines()[0])


def main():
    p511 = open(os.path.join(RES, "prompt511.txt"), encoding="utf-8").read()
    p16k = open(os.path.join(RES, "prompt16k.txt"), encoding="utf-8").read()
    B48 = r"C:/models/llama.cpp/b13548/llama-server.exe"
    cmd = [B48, "-m", r"C:/models/inkling-2-mini/gguf/Inkling-2-Mini-UD-Q4_K_XL.gguf",
           "--mmproj", r"C:/models/inkling-2-mini/gguf/mmproj-F16.gguf",
           "-ngl", "99", "-c", "16384", "-fa", "on", "-np", "1",
           "-cmoe", "-ub", "4096", "-b", "4096", "-t", "12", "-tb", "12",
           "--moe-cache-mib", "4480", "--moe-cache-cpu-share", "0.95",
           "--host", "127.0.0.1", "--port", str(PORT)]
    log = open(os.path.join(ROOT, "results", "peaks_run_server.log"), "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    out = {}
    try:
        t0 = time.time()
        while time.time() - t0 < 300:
            try:
                if json.loads(op.open(BASE + "/health", timeout=5).read()).get("status") == "ok":
                    break
            except Exception:
                time.sleep(1)
        out["load_s"] = round(time.time() - t0, 1)
        # прогрев
        post("/v1/chat/completions", {"messages": [{"role": "user", "content": "[w] " + p511}], "max_tokens": 16, "temperature": 0})
        # 16k
        stop = False
        vpeak = [0]; rpeak = [0]
        def sample():
            p = psutil.Process(proc.pid) if psutil else None
            while not stop:
                try: vpeak[0] = max(vpeak[0], vram())
                except Exception: pass
                if p:
                    try: rpeak[0] = max(rpeak[0], p.memory_info().rss / 1e6)
                    except Exception: pass
                time.sleep(0.25)
        th = threading.Thread(target=sample, daemon=True); th.start()
        r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "[16k] " + p16k}], "max_tokens": 16, "temperature": 0}, timeout=3600)
        stop = True; th.join(timeout=5)
        t = r.get("timings", {})
        out["long16k"] = {"prompt_n": t.get("prompt_n"), "prompt_ms": round(t.get("prompt_ms", 0)),
                          "prompt_tps": round(t.get("prompt_per_second", 0), 1),
                          "predicted_n": t.get("predicted_n"), "predicted_tps": round(t.get("predicted_per_second", 0), 1)}
        out["peak_vram_16k_mib"] = vpeak[0]
        out["peak_rss_16k_mb"] = round(rpeak[0])
        print(json.dumps(out, ensure_ascii=False), flush=True)
    finally:
        try: proc.terminate(); proc.wait(timeout=20)
        except Exception:
            try: proc.kill()
            except Exception: pass
        log.close()
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
