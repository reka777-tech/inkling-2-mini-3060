"""kv_plan.py — оценка KV-бюджета по метаданным GGUF (без загрузки модели).

    python kv_plan.py model.gguf [ctx ...]

Печатает: слои, KV-головы, head_dim, байт на токен, размер KV на каждый контекст (f16/q8_0/q4_0).
"""
import os
import struct
import sys

GGUF_MAGIC = b"GGUF"
# gguf value types
T_UINT8, T_INT8, T_UINT16, T_INT16, T_UINT32, T_INT32 = 0, 1, 2, 3, 4, 5
T_FLOAT32, T_BOOL, T_STRING, T_ARRAY, T_UINT64, T_INT64, T_FLOAT64 = 6, 7, 8, 9, 10, 11, 12


class R:
    def __init__(self, f):
        self.f = f

    def raw(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError
        return b

    def u32(self):
        return struct.unpack("<I", self.raw(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.raw(8))[0]

    def string(self):
        n = self.u64()
        return self.raw(n).decode("utf-8", "replace")

    def scalar(self, t):
        if t == T_UINT8:
            return self.raw(1)[0]
        if t == T_INT8:
            return struct.unpack("<b", self.raw(1))[0]
        if t == T_UINT16:
            return struct.unpack("<H", self.raw(2))[0]
        if t == T_INT16:
            return struct.unpack("<h", self.raw(2))[0]
        if t == T_UINT32:
            return self.u32()
        if t == T_INT32:
            return struct.unpack("<i", self.raw(4))[0]
        if t == T_FLOAT32:
            return struct.unpack("<f", self.raw(4))[0]
        if t == T_BOOL:
            return self.raw(1)[0] != 0
        if t == T_UINT64:
            return self.u64()
        if t == T_INT64:
            return struct.unpack("<q", self.raw(8))[0]
        if t == T_FLOAT64:
            return struct.unpack("<d", self.raw(8))[0]
        raise ValueError(f"unknown scalar type {t}")

    def skip_value(self, t):
        if t == T_STRING:
            n = self.u64(); self.raw(n); return
        if t == T_ARRAY:
            et = self.u32(); n = self.u64()
            for _ in range(n):
                self.skip_value(et)
            return
        size = {T_UINT8: 1, T_INT8: 1, T_UINT16: 2, T_INT16: 2, T_UINT32: 4, T_INT32: 4,
                T_FLOAT32: 4, T_BOOL: 1, T_UINT64: 8, T_INT64: 8, T_FLOAT64: 8}[t]
        self.raw(size)


def read_meta(path):
    meta = {}
    with open(path, "rb") as f:
        r = R(f)
        if r.raw(4) != GGUF_MAGIC:
            raise SystemExit("not a GGUF file")
        ver = r.u32()
        n_tensors = r.u64()
        n_kv = r.u64()
        for _ in range(n_kv):
            k = r.string()
            t = r.u32()
            if t == T_STRING:
                meta[k] = r.string()
            elif t == T_ARRAY:
                et = r.u32(); n = r.u64()
                if et in (T_UINT8, T_INT8, T_UINT16, T_INT16, T_UINT32, T_INT32, T_FLOAT32, T_BOOL, T_UINT64, T_INT64, T_FLOAT64) and n <= 64:
                    meta[k] = [r.scalar(et) for _ in range(n)]
                else:
                    for _ in range(n):
                        r.skip_value(et)
                    meta[k] = f"<array n={n}>"
            else:
                meta[k] = r.scalar(t)
    return meta, ver, n_tensors, n_kv


def pick(meta, suffix):
    for k, v in meta.items():
        if k.endswith(suffix):
            return k, v
    return None, None


def main():
    path = sys.argv[1]
    ctxs = [int(x) for x in sys.argv[2:]] or [4096, 8192, 16384, 32768, 65536, 131072]
    meta, ver, nt, nk = read_meta(path)
    L = None
    for key in ("block_count", "n_layer", "n_layers"):
        k, v = pick(meta, "." + key) or pick(meta, key)
        if isinstance(v, int):
            L = v; print(f"{k} = {v}"); break
    heads = None
    for key in ("attention.head_count_kv",):
        k, v = pick(meta, "." + key)
        if v is not None:
            print(f"{k} = {v}")
            heads = v if isinstance(v, (int, list)) else None
    k2, hc = pick(meta, ".attention.head_count")
    if hc is not None:
        print(f"{k2} = {hc}")
    kd = None
    for key in ("attention.key_length",):
        k, v = pick(meta, "." + key)
        if isinstance(v, int):
            kd = v; print(f"{k} = {v}")
    ke, emb = pick(meta, ".embedding_length")
    if emb is not None:
        print(f"{ke} = {emb}")
    va = None
    for key in ("attention.value_length",):
        k, v = pick(meta, "." + key)
        if isinstance(v, int):
            va = v
    if heads is None and isinstance(emb, int) and isinstance(hc, int):
        print("attention.head_count_kv not found — assuming MHA (kv heads = heads)")
        heads = hc
    if kd is None and isinstance(emb, int) and isinstance(hc, int) and hc:
        kd = emb // hc
        print(f"key_length inferred = embedding_length / head_count = {kd}")
    if not (L and heads and kd):
        print("cannot infer KV shape from metadata; keys sample:", list(meta)[:20])
        return
    vd = va if va else kd
    per_layer_heads = heads if isinstance(heads, list) else [heads] * L
    per_tok = sum(h * (kd + vd) * 2 for h in per_layer_heads)  # f16: K + V bytes per token
    print(f"\nmodel: {os.path.basename(path)} ({os.path.getsize(path)/1e9:.2f} GB)")
    for k, v in meta.items():
        if ".loop." in k:
            print(f"{k} = {v}")
    print(f"layers={L} kv_heads={heads} k_dim={kd} v_dim={vd} -> f16 KV: {per_tok/1024:.1f} KiB/token\n")
    print(f"{'ctx':>8} {'f16 GB':>9} {'q8_0 GB':>9} {'q4_0 GB':>9}")
    for c in ctxs:
        b = per_tok * c
        print(f"{c:>8} {b/1e9:9.2f} {b*0.5/1e9:9.2f} {b*0.25/1e9:9.2f}")


if __name__ == "__main__":
    main()
