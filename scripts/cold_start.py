# -*- coding: utf-8 -*-
"""cold_start.py — почему первый промпт после старта в 6–7 раз медленнее.

Сценарии (каждый — свежий процесс llama-server, тот же конфиг, что в статье):
  A: [p511, p511]   — воспроизвести «холодный → тёплый» (41.5 → 295.9 ток/с)
  B: рестарт без ребута, [p511] — если быстро: причина в кэше страниц ОС (веса читались с диска);
     если снова медленно: причина внутри процесса (кэш экспертов на GPU / инициализация ядер)
  C: рестарт, [p128, p128] — холодная задержка постоянная (не зависит от длины) или ∝ токенам

Пишет results.json: load_s, prompt_n, prompt_ms, prompt_tps, gen_tps, VRAM до/после,
байты чтения процесса (io_counters) за запрос.
"""
import json
import os
import subprocess
import time
import urllib.request

import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "http://127.0.0.1:8092"
B48 = r"C:/models/llama.cpp/b13548/llama-server.exe"
MODEL = r"C:/models/inkling-2-mini/gguf/Inkling-2-Mini-UD-Q4_K_XL.gguf"
MMPROJ = r"C:/models/inkling-2-mini/gguf/mmproj-F16.gguf"
CMD = [B48, "-m", MODEL, "--mmproj", MMPROJ, "-ngl", "99", "-c", "16384", "-fa", "on",
       "-np", "1", "-cmoe", "-ub", "4096", "-b", "4096", "-t", "12", "-tb", "12",
       "--moe-cache-mib", "4480", "--moe-cache-cpu-share", "0.95",
       "--host", "127.0.0.1", "--port", "8092"]
OP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def make_text(n_chars):
    out, i, tot = [], 1, 0
    while tot < n_chars:
        s = "Запись %04d: заказ №%05d, сумма %d руб., склад %d.\n" % (i, i * 7 % 100000, i * 137 % 100000, i % 12 + 1)
        out.append(s)
        tot += len(s)
        i += 1
    return "".join(out)[:n_chars]


def vram():
    o = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
    return int(o.strip().splitlines()[0])


def start(tag):
    log = open(os.path.join(HERE, "server_%s.log" % tag), "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(CMD, stdout=log, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    t0 = time.time()
    while time.time() - t0 < 300:
        try:
            if json.loads(OP.open(BASE + "/health", timeout=5).read()).get("status") == "ok":
                break
        except Exception:
            time.sleep(0.5)
    else:
        raise RuntimeError("server did not start")
    return proc, log, round(time.time() - t0, 1)


def stop(proc, log):
    try:
        proc.terminate()
        proc.wait(timeout=20)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    log.close()
    time.sleep(1.5)


def raw_completion(prompt, n_predict=64):
    body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0,
            "cache_prompt": False, "stream": False}
    req = urllib.request.Request(BASE + "/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    with OP.open(req, timeout=1800) as r:
        d = json.loads(r.read())
    wall = time.time() - t0
    t = d.get("timings", {})
    return {
        "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"),
        "prompt_ms": round(t.get("prompt_ms", 0)), "prompt_tps": round(t.get("prompt_per_second", 0), 1),
        "predicted_n": t.get("predicted_n"), "predicted_tps": round(t.get("predicted_per_second", 0), 1),
        "wall_s": round(wall, 2),
    }


def request(proc, prompt, tag, idx, n_predict=64):
    p = psutil.Process(proc.pid)
    io0 = p.io_counters().read_bytes
    v0 = vram()
    try:
        io0p = p.io_counters().read_chars
    except Exception:
        io0p = None
    res = raw_completion(prompt, n_predict)
    io1 = p.io_counters().read_bytes
    v1 = vram()
    res.update({"session": tag, "idx": idx, "vram_before_mib": v0, "vram_after_mib": v1,
                "proc_read_mb": round((io1 - io0) / 1e6, 1)})
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return res


def session(tag, prompts, n_predict=64):
    proc, log, load_s = start(tag)
    out = {"tag": tag, "load_s": load_s, "vram_after_load": vram(), "rows": []}
    try:
        for i, pr in enumerate(prompts):
            out["rows"].append(request(proc, pr, tag, i, n_predict))
    finally:
        stop(proc, log)
    return out


def main():
    p511 = make_text(1900)
    p128 = make_text(420)
    allout = []
    allout.append(session("A_fresh_511", [p511, p511]))
    allout.append(session("B_restart_511", [p511]))
    allout.append(session("C_restart_128", [p128, p128]))
    json.dump(allout, open(os.path.join(HERE, "results.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved results.json")


if __name__ == "__main__":
    main()
