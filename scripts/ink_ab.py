# -*- coding: utf-8 -*-
"""Inkling A/B: start llama-server (b12924 or b13548) with given args, measure prefill + gen at ~2k prompt."""
import json, os, subprocess, sys, time, urllib.request

PORT = 8092
BASE = f"http://127.0.0.1:{PORT}"
CNW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
OUT = r"C:\Users\MAG\AppData\Local\hermes\cache\scratch\kvslide\ink_ab.jsonl"


def post(path, payload, timeout=900):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()), time.time() - t0


def http(path, timeout=10):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read())


def make_text(n_chars):
    out, i, tot = [], 1, 0
    while tot < n_chars:
        s = f"Запись {i:04d}: заказ №{i*7%100000:05d}, сумма {i*137%100000} руб., склад {i%12+1}.\n"
        out.append(s); tot += len(s); i += 1
    return "".join(out)[:n_chars]


def build_prompt(target=2048):
    lo, hi = int(target * 1.2), int(target * 4.0)
    best = make_text(lo)
    while lo < hi:
        mid = (lo + hi) // 2
        n = len(post("/tokenize", {"content": make_text(mid)})[0]["tokens"])
        if n <= target:
            best = make_text(mid); lo = mid + 1
        else:
            hi = mid - 1
    return best


def run(tag, cmd):
    log = open(os.path.join(os.path.dirname(OUT), f"ink_ab_{tag}.log"), "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, creationflags=CNW)
    t0 = time.time()
    try:
        while time.time() - t0 < 180:
            if proc.poll() is not None:
                break
            try:
                if http("/health").get("status") == "ok":
                    break
            except Exception:
                time.sleep(0.5)
        else:
            pass
        load_s = time.time() - t0
        if proc.poll() is not None:
            log.flush()
            return {"tag": tag, "error": "server exited", "tail": open(log.name, encoding="utf-8", errors="replace").read()[-400:]}
        p = build_prompt(512)
        ntok = len(post("/tokenize", {"content": p})[0]["tokens"])
        rows = []
        for k in (1,):
            res, wall = post("/completion", {"prompt": p, "n_predict": 64, "temperature": 0, "cache_prompt": False})
            t = res.get("timings", {})
            rows.append({"prompt_tps": round(t.get("prompt_per_second", -1), 1), "prompt_ms": round(t.get("prompt_ms", -1)),
                         "gen_tps": round(t.get("predicted_per_second", -1), 2), "gen_ms": round(t.get("predicted_ms", -1))})
        return {"tag": tag, "load_s": round(load_s, 1), "ntok": ntok, "rows": rows}
    finally:
        try:
            proc.terminate(); proc.wait(timeout=15)
        except Exception:
            try: proc.kill()
            except Exception: pass
        log.close(); time.sleep(1)


if __name__ == "__main__":
    M = "C:/models/inkling-2-mini/gguf/Inkling-2-Mini-UD-Q4_K_XL.gguf"
    MM = "C:/models/inkling-2-mini/gguf/mmproj-F16.gguf"
    B48 = "C:/models/llama.cpp/b13548/llama-server.exe"
    B24 = "C:/models/llama.cpp/b12924/llama-server.exe"
    common = ["-m", M, "--mmproj", MM, "-ngl", "99", "-c", "16384", "-fa", "on", "-np", "1",
              "--host", "127.0.0.1", "--port", "8092"]
    old_ot = ["-ot", r"blk\.(0|1|2|3|4|5|1[89]|2[0-3])\.ffn_.*_exps=CPU"]
    cfgs = [
        ("b12924_old_ot", [B24] + common + old_ot),
        ("b13548_old_ot", [B48] + common + old_ot),
        ("b13548_cmoe_c6016_s095", [B48] + common + ["-cmoe", "-ub", "4096", "-b", "4096", "-t", "12", "-tb", "12",
                                                       "--moe-cache-mib", "6016", "--moe-cache-cpu-share", "0.95"]),
        ("b13548_cmoe_c4480_s095", [B48] + common + ["-cmoe", "-ub", "4096", "-b", "4096", "-t", "12", "-tb", "12",
                                                       "--moe-cache-mib", "4480", "--moe-cache-cpu-share", "0.95"]),
        ("b13548_cmoe_c4480_s098", [B48] + common + ["-cmoe", "-ub", "4096", "-b", "4096", "-t", "12", "-tb", "12",
                                                       "--moe-cache-mib", "4480", "--moe-cache-cpu-share", "0.98"]),
        ("b13548_cmoe_c4480_s000", [B48] + common + ["-cmoe", "-ub", "4096", "-b", "4096", "-t", "12", "-tb", "12",
                                                       "--moe-cache-mib", "4480", "--moe-cache-cpu-share", "0.0"]),
    ]
    which = sys.argv[1:] or [c[0] for c in cfgs]
    for tag, cmd in cfgs:
        if tag not in which:
            continue
        r = run(tag, cmd)
        print(json.dumps(r, ensure_ascii=False), flush=True)
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
