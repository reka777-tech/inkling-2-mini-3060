#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Сколько параметров реально изменено облитерацией (замер 01.01).

Проверено с пакетом gguf с PyPI (uv run --with gguf, Python 3.11).
Сравнивает два GGUF одной архитектуры — базу (Inkling-2-Mini UD-Q4_K_XL) и
OBLITERATED (v2e, IQ4_NL) — по деквантованным весам, тензор за тензором.
Сборки квантованы по-разному (база: внимание Q8_0, эксперты NVFP4; abl: IQ4_NL),
поэтому сравнивать байты нельзя: считаем относительную разницу норм
||W_abl − W_base|| / ||W_base|| и вычитаем уровень шума квантования, взятый по
заведомо нетронутым слоям (0–3 и 22–23 у attn_output).

Запуск (нужен пакет gguf; на ПК — через uv):
    uv run --with gguf python scripts/abl_share.py \
        --base C:/models/inkling-2-mini/gguf/Inkling-2-Mini-UD-Q4_K_XL.gguf \
        --abl  E:/models/abl/Inkling-2-Mini-OBLITERATED-v2e-IQ4_NL.gguf \
        --out  data/abl_share.json

Эксперты (ffn_*_exps: 94 % параметров) пропущены: у базы они в NVFP4 с
отдельными .scale-тензорами, прямое сравнение после деквантования даёт
корреляцию ~0,92 (шум формата) — для поиска правки в 7–12 % не годится.
"""
import argparse
import json
import re
import statistics

import numpy as np
import gguf
from gguf.quants import dequantize

ZONES = {
    "before_0_3": list(range(0, 4)),
    "pre_loop_4_5": [4, 5],
    "loop_core_6_17": list(range(6, 18)),
    "coda_18_21": list(range(18, 22)),
    "final_22_23": [22, 23],
}


def load(path):
    r = gguf.GGUFReader(path)
    return {t.name: t for t in r.tensors}


def rel_diff(tb, ta):
    b, a = tb[0], ta[0]
    db = dequantize(np.asarray(b.data).reshape(-1), b.tensor_type).astype(np.float32, copy=False)
    da = dequantize(np.asarray(a.data).reshape(-1), a.tensor_type).astype(np.float32, copy=False)
    nb = float(np.linalg.norm(db))
    na = float(np.linalg.norm(da))
    return dict(n=int(db.size), base=b.tensor_type.name, abl=a.tensor_type.name,
                rel_diff=round(float(np.linalg.norm(db - da) / nb), 4),
                corr=round(float(np.dot(db, da) / (nb * na)), 6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--abl", required=True)
    ap.add_argument("--out", default="data/abl_share.json")
    a = ap.parse_args()

    tb, ta = load(a.base), load(a.abl)
    rows = {}
    for name in sorted(set(tb) & set(ta)):
        if "exps" in name or name.endswith(".scale"):
            continue
        if int(np.prod(tb[name].shape)) < 200_000:   # мелкие 1-D/F32 — байты и так видны
            continue
        rows[name] = rel_diff((tb[name],), (ta[name],))
        print("%-38s %-6s %-8s rel=%.4f" % (name, rows[name]["base"], rows[name]["abl"],
                                            rows[name]["rel_diff"]), flush=True)

    ao = {L: rows["blk.%d.attn_output.weight" % L]["rel_diff"] for L in range(24)}
    ar = {L: rows["blk.%d.attn_rel.weight" % L]["rel_diff"] for L in range(24)}
    base_noise = statistics.mean(ao[L] for L in ZONES["before_0_3"] + ZONES["final_22_23"])
    zones = {}
    for z, ls in ZONES.items():
        vals = [ao[L] for L in ls]
        est = [max(v * v - base_noise * base_noise, 0.0) ** 0.5 for v in vals]
        zones[z] = dict(layers=ls, rel_min=min(vals), rel_max=max(vals),
                        est_min=round(min(est), 4), est_max=round(max(est), 4),
                        est_mean=round(statistics.mean(est), 4))

    # изменённые = слои, где оценка выше шума с запасом (>= 2 п.п.)
    changed = [L for L in range(24)
               if max(ao[L] ** 2 - base_noise ** 2, 0.0) ** 0.5 >= 0.02]
    n_out = 3072 * 2304
    total = 26_070_390_272
    nonexpert = sum(r["n"] for r in rows.values())
    res = dict(
        method="dequantize both GGUFs, per-tensor relative Frobenius difference, "
               "quantization noise estimated from layers 0-3 and 22-23 of attn_output "
               "(the card names 22-23 as skipped; 0-3 are not mentioned - taken as untouched, "
               "their difference equals that of 22-23)",
        base=a.base, abl=a.abl,
        quant_noise_attn_output=round(base_noise, 4),
        attn_output_rel={str(L): ao[L] for L in range(24)},
        attn_rel_rel={str(L): ar[L] for L in range(24)},
        zones=zones,
        changed_layers=changed,
        changed_params=len(changed) * n_out,
        changed_share=round(len(changed) * n_out / total, 5),
        nonexpert_params=nonexpert,
        experts_share_est=round(1 - nonexpert / total, 4),
        note="experts (about 94% of params: total minus compared non-expert tensors) are not "
             "compared: base keeps them in NVFP4 with separate scale tensors, dequantized "
             "correlation 0.92 - format noise; the model card names only attention output "
             "weights as edited",
        tensors=rows,
    )
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
    print("noise=%.4f changed layers=%s params=%d share=%.3f%% -> %s" %
          (base_noise, changed, res["changed_params"], res["changed_share"] * 100, a.out))


if __name__ == "__main__":
    main()
