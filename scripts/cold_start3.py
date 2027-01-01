# -*- coding: utf-8 -*-
"""cold_start3.py — решающий тест: вытеснить кэш страниц Windows давлением памяти ~48 ГБ
и проверить, вернётся ли «холодная» скорость первого прохода при уже тёплом кэше GPU.

Сценарий: старт сервера → 3 запроса (выход на установившийся ~2.2 с) →
mmap ~48 ГБ (вытесняет standby-кэш файла модели) → запрос 4 → запрос 5.
Пишет results3.json: prompt_ms и disk_read_mb на каждый запрос.
"""
import json
import mmap
import os
import subprocess
import time
import urllib.request

import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "http://127.0.0.1:8092"
CMD = [r"C:/models/llama.cpp/b13548/llama-server.exe",
       "-m", r"C:/models/inkling-2-mini/gguf/Inkling-2-Mini-UD-Q4_K_XL.gguf",
       "--mmproj", r"C:/models/inkling-2-mini/gguf/mmproj-F16.gguf",
       "-ngl", "99", "-c", "16384", "-fa", "on", "-np", "1",
       "-cmoe", "-ub", "4096", "-b", "4096", "-t", "12", "-tb", "12",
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


def ask(prompt, n_predict=64):
    body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0, "cache_prompt": False, "stream": False}
    req = urllib.request.Request(BASE + "/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    d0 = psutil.disk_io_counters().read_bytes
    with OP.open(req, timeout=1800) as r:
        d = json.loads(r.read())
    d1 = psutil.disk_io_counters().read_bytes
    t = d.get("timings", {})
    return {"prompt_n": t.get("prompt_n"), "prompt_ms": round(t.get("prompt_ms", 0)),
            "prompt_tps": round(t.get("prompt_per_second", 0), 1), "disk_read_mb": round((d1 - d0) / 1e6, 1)}


def main():
    log = open(os.path.join(HERE, "server_e3.log"), "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(CMD, stdout=log, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    t0 = time.time()
    while time.time() - t0 < 300:
        try:
            if json.loads(OP.open(BASE + "/health", timeout=5).read()).get("status") == "ok":
                break
        except Exception:
            time.sleep(0.5)
    out = {"load_s": round(time.time() - t0, 1), "rows": []}
    p511 = make_text(1900)
    try:
        for i in range(3):
            out["rows"].append(ask(p511))
            print("warm%d" % i, json.dumps(out["rows"][-1], ensure_ascii=False), flush=True)
        gb = 48
        vm = psutil.virtual_memory()
        out["before_pressure"] = {"avail_gb": round(vm.available / 1e9, 1)}
        m = mmap.mmap(-1, int(gb * 1024 ** 3))
        chunk = b"\x01" * (1 << 24)
        off, size = 0, int(gb * 1024 ** 3)
        while off < size:
            n = min(len(chunk), size - off)
            m[off:off + n] = chunk[:n]
            off += n
        vm2 = psutil.virtual_memory()
        out["pressure"] = {"gb": gb, "avail_after_gb": round(vm2.available / 1e9, 1)}
        m.close()
        time.sleep(1)
        for i in range(2):
            out["rows"].append(ask(p511))
            print("post_pressure%d" % i, json.dumps(out["rows"][-1], ensure_ascii=False), flush=True)
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=20)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        log.close()
    json.dump(out, open(os.path.join(HERE, "results3.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved results3.json")


if __name__ == "__main__":
    main()
