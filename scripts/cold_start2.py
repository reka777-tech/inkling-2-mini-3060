# -*- coding: utf-8 -*-
"""cold_start2.py — проверка гипотезы «холодный первый проход = чтение весов с диска (кэш страниц Windows)».

Сценарий: сервер Inkling (конфиг 018) стартует; запрос 1 (кэш страниц тёплый после прошлых прогонов);
затем давление на память (анонимный mmap ~34 ГБ) должно вытеснить страницы файла модели из standby-кэша;
запрос 2 → если снова медленно и при этом счётчик чтения диска вырос на ~17 ГБ — гипотеза подтверждена.
Пишет results2.json: prompt_ms/токены, прирост Disk Read Bytes по psutil за запрос, Cache Bytes.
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


def disk_read_bytes():
    c = psutil.disk_io_counters()
    return c.read_bytes if c else 0


def raw_completion(prompt, n_predict=64):
    body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0,
            "cache_prompt": False, "stream": False}
    req = urllib.request.Request(BASE + "/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    d0 = disk_read_bytes()
    t0 = time.time()
    with OP.open(req, timeout=1800) as r:
        d = json.loads(r.read())
    wall = time.time() - t0
    d1 = disk_read_bytes()
    t = d.get("timings", {})
    return {"prompt_n": t.get("prompt_n"), "prompt_ms": round(t.get("prompt_ms", 0)),
            "prompt_tps": round(t.get("prompt_per_second", 0), 1),
            "predicted_tps": round(t.get("predicted_per_second", 0), 1),
            "wall_s": round(wall, 2), "disk_read_mb": round((d1 - d0) / 1e6, 1)}


def pressure(gb):
    size = int(gb * 1024 ** 3)
    m = mmap.mmap(-1, size)
    chunk = b"\x01" * (1 << 24)
    off = 0
    while off < size:
        n = min(len(chunk), size - off)
        m[off:off + n] = chunk[:n]
        off += n
    return m


def main():
    log = open(os.path.join(HERE, "server_e2.log"), "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(CMD, stdout=log, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    t0 = time.time()
    while time.time() - t0 < 300:
        try:
            if json.loads(OP.open(BASE + "/health", timeout=5).read()).get("status") == "ok":
                break
        except Exception:
            time.sleep(0.5)
    out = {"load_s": round(time.time() - t0, 1), "ram_total_gb": round(psutil.virtual_memory().total / 1e9, 1)}
    try:
        p511 = make_text(1900)
        out["q1_warm_pages"] = raw_completion(p511)
        print("q1", json.dumps(out["q1_warm_pages"], ensure_ascii=False), flush=True)
        vm_before = psutil.virtual_memory()
        m = pressure(34)
        out["pressure_gb"] = 34
        out["ram_after_pressure"] = {"used_gb": round(psutil.virtual_memory().used / 1e9, 1),
                                     "avail_gb": round(psutil.virtual_memory().available / 1e9, 1)}
        m.close()
        time.sleep(1)
        out["q2_after_pressure"] = raw_completion(p511)
        print("q2", json.dumps(out["q2_after_pressure"], ensure_ascii=False), flush=True)
        out["q3_after"] = raw_completion(p511)
        print("q3", json.dumps(out["q3_after"], ensure_ascii=False), flush=True)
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
    json.dump(out, open(os.path.join(HERE, "results2.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved results2.json")


if __name__ == "__main__":
    main()
