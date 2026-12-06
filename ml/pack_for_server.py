"""Упаковать всё нужное для обучения в один zip, чтобы Сания запустила его на GPU (у тебя GPU нет).

    python -m ml.pack_for_server --out for_saniya.zip
    # по умолчанию кладёт: обучающий индекс и кропы, split.json, pseudo_labels.csv, индексы и кропы MEVA-теста
    # (data/video1, data/video2) и, если есть, КБТУ (kbtu_crops_index.json)
    python -m ml.pack_for_server --out for_saniya.zip --no-kbtu

В архив идут только КРОПЫ (full и torso) оставленных кропов и индексы, без кадров и без видео. В индексах пути
переписываются на относительные с прямыми слэшами. Сания распаковывает архив В КОРЕНЬ репозитория (структура data/... та же):
    unzip for_saniya.zip && python -m ml.train --kind siglip_ft --mode separate --attrs color type gender --device cuda:1
В архиве лежит ЛЮДИ: передавай только внутри команды, в репозиторий не коммить (*.zip уже в .gitignore).
В архиве также RUN.txt с точными командами.
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RUN = """Распаковать в корень репозитория, затем (GPU: сначала check_gpu.sh):
python -m ml.train --kind vanilla   --mode separate --attrs color type gender --device cuda:1     # T62, если не успел Арай на CPU
python -m ml.train --kind siglip_ft --mode separate --attrs color type gender --device cuda:1     # T63
python -m ml.train --kind siglip_ft --mode multi    --attrs color type gender --device cuda:1     # T64
python -m ml.summarize_models
Результаты (models/<id>/, results/) отправить Араю: zip -r results_for_arai.zip models results
"""


def rel(p, base):
    q = Path(str(p).replace("\\", "/"))
    if q.is_absolute():
        try:
            q = q.relative_to(base)
        except ValueError:
            raise SystemExit(f"путь вне репозитория: {p} (запускай из корня и держи данные в data/)")
    return q.as_posix()


def collect(index_path, base):
    """-> (переписанный индекс, список файлов-кропов)."""
    items = json.loads(Path(index_path).read_text(encoding="utf-8"))
    files = []
    for c in items:
        for k in ("path", "full_path"):
            if c.get(k):
                c[k] = rel(c[k], base)
                if c.get("kept"):
                    files.append(c[k])
    return items, files


def pack(out, indexes, extra_files, base=Path(".")):
    """indexes: пути или маски (*). -> (число кропов в архиве, список не найденных файлов)."""
    import glob
    base = Path(base).resolve()
    n_img, missing = 0, []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for pat in indexes:
            hits = sorted(glob.glob(str(pat)))  # маску * PowerShell сам не раскрывает
            if not hits:
                print(f"  ! нет индекса {pat}: пропускаю")
            for ip in hits:
                items, files = collect(ip, base)
                z.writestr(rel(Path(ip).resolve(), base), json.dumps(items, ensure_ascii=False, indent=1))
                for f in sorted(set(files)):
                    fp = base / f
                    if fp.exists():
                        z.write(fp, f)
                        n_img += 1
                    else:
                        missing.append(f)
        for ef in extra_files:
            ef = Path(ef)
            if ef.exists():
                z.write(ef.resolve(), rel(ef.resolve(), base))
            else:
                print(f"  ! нет файла {ef}: пропускаю")
        z.writestr("RUN.txt", RUN)
    return n_img, missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", default="for_saniya.zip")
    ap.add_argument("--train-dir", default="data/train", help="папка запуска build_train_set (например data/train_v2)")
    ap.add_argument("--train-index", default=None)
    ap.add_argument("--test-index", nargs="+", default=["data/video1/crops/*crops_index.json", "data/video2/crops/*crops_index.json"])
    ap.add_argument("--kbtu-index", default="kbtu_crops_index.json")
    ap.add_argument("--no-kbtu", action="store_true")
    ap.add_argument("--extra", nargs="*", default=None)
    a = ap.parse_args()
    td = a.train_dir.rstrip("/\\")
    a.train_index = a.train_index or f"{td}/train_crops_index.json"
    a.extra = a.extra if a.extra is not None else [f"{td}/split.json", f"{td}/pseudo_labels.csv", f"{td}/clips.txt"]
    idx = [a.train_index, *a.test_index] + ([] if a.no_kbtu else [a.kbtu_index])
    n, missing = pack(a.out, idx, a.extra, Path("."))
    print(f"в {a.out}: кропов {n}; размер {Path(a.out).stat().st_size / 2**20:.1f} МБ")
    if missing:
        print(f"! не найдено файлов кропов: {len(missing)}, например {missing[:3]}")
    print("Передай Сании внутри команды (там люди), в репозиторий не коммить.")


if __name__ == "__main__":
    main()
