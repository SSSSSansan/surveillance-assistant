"""Сверка двух CSV предсказаний классификатора (контракт eval/cascade.py) по общим кропам: метки и max-уверенность.

    python -m eval.compare_cls_preds --a results/preds_siglip_separate.csv --b kbtu_local/mine.csv [--max-conf-diff 0.01]

Ключ кропа: video_id + snapshot_id + person_idx. По каждой голове (color, type, gender), где есть у обоих: сколько меток совпало,
максимальная и средняя разница уверенности (|conf_a - conf_b|), список расхождений меток (только ключи и значения). Код выхода 2, если метки разошлись;
код 3, если метки совпали, но максимальная разница уверенности больше --max-conf-diff (по умолчанию 0.01; в CSV уверенность
округлена до 4 знаков, поэтому порог не нулевой). Годится и для сверки одного прогона на разных устройствах (cpu / mps).
"""
import argparse
import csv
import sys

HEADS = ("color", "type", "gender")


def load(path):
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            out[(r["video_id"], r["snapshot_id"], int(r["person_idx"]))] = r
    return out


def compare(a, b):
    keys = sorted(set(a) & set(b))
    res = {"common": len(keys), "only_a": len(set(a) - set(b)), "only_b": len(set(b) - set(a)), "heads": {}}
    for h in HEADS:
        n = same = 0
        diffs, bad = [], []
        for k in keys:
            pa, pb = a[k].get(f"{h}_pred", ""), b[k].get(f"{h}_pred", "")
            ca, cb = a[k].get(f"{h}_conf", ""), b[k].get(f"{h}_conf", "")
            if not (pa and pb and ca != "" and cb != ""):
                continue
            n += 1
            same += pa == pb
            if pa != pb:
                bad.append((k, pa, pb, float(ca), float(cb)))
            diffs.append(abs(float(ca) - float(cb)))
        if n:
            res["heads"][h] = {"n": n, "same": same, "max_diff": max(diffs), "mean_diff": sum(diffs) / n, "mismatch": bad}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="Сверка двух CSV предсказаний классификатора")
    ap.add_argument("--a", required=True, help="эталонный CSV (например, с сервера)")
    ap.add_argument("--b", required=True)
    ap.add_argument("--max-conf-diff", type=float, default=0.01)
    ns = ap.parse_args(argv)
    res = compare(load(ns.a), load(ns.b))
    print(f"общих кропов: {res['common']} (только в A: {res['only_a']}, только в B: {res['only_b']})")
    labels_ok = res["common"] > 0
    conf_ok = True
    for h, s in res["heads"].items():
        print(f"  {h:6s} меток совпало {s['same']} из {s['n']}; max |Δ уверенности| = {s['max_diff']:.4f}, средняя {s['mean_diff']:.4f}")
        for k, pa, pb, ca, cb in s["mismatch"]:
            print(f"    расхождение: {k}: A={pa} ({ca}), B={pb} ({cb})")
        labels_ok &= s["same"] == s["n"]
        conf_ok &= s["max_diff"] <= ns.max_conf_diff
    print("метки: " + ("СОВПАЛИ" if labels_ok else "РАЗОШЛИСЬ") +
          "; уверенность: " + ("в пределах" if conf_ok else "ВЫШЕ") + f" порога {ns.max_conf_diff}")
    return 2 if not labels_ok else (0 if conf_ok else 3)


if __name__ == "__main__":
    sys.exit(main())
