"""T54. Проверка гендера по кропам с подсказкой VLM: подготовка страницы проверки и слияние в копии разметки.

Гендер здесь «воспринимаемый внешний признак» по кропу (male / female / unknown; unknown = по кропу не определить).
Люди проверяют ответы VLM (промпт E), а не размечают с нуля.

Шаги (запускать из корня репозитория):
  1. Подготовка. На каждого разметчика получается HTML-страница и CSV-запасной вариант:
       python -m eval.gender_review prepare --pred server_runs2/flat/pred_clothing_qwen3.5-4b-awq_R1_E.jsonl
     Результат лежит в data/gender_review/ (папка data/ в .gitignore). Страница открывается двойным щелчком, кропы
     читаются с диска по путям file://, никуда не отправляются. Кнопки m / f / u и стрелки; «Скачать CSV» сохраняет
     gender_review_<имя>.csv. Без подсказки (чтобы не было якоря): добавить --blind.
  2. Слияние. Исходные gold_people_*.csv не меняются: пишется копия в eval/gold_real_gender/ (с резервом, если файл есть):
       python -m eval.gender_review merge --review data/gender_review/gender_review_saniya.csv \
           --gold eval/gold_real/gold_people_saniya.csv
  3. Проверка: python -m eval.gender_eval --gold "eval/gold_real_gender/gold_people_*.csv" --pred "server_runs2/flat/*_E*.jsonl"

Копия не попадает под маску eval/gold_real/gold_people_*.csv, поэтому одного разметчика не посчитают дважды.
ЭФФЕКТ ЯКОРЯ: по умолчанию в графе gender стоит предположение VLM. Человек правит только ошибки, поэтому согласие между
людьми может быть завышено, а accuracy VLM против такого эталона тоже. В отчётах это пишется явно (колонка gender_hint).
"""
import argparse
import csv
import datetime
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VALUES = ("male", "female", "unknown")
REVIEW_COLS = ["video_id", "snapshot_id", "person_idx", "crop_id", "vlm_gender", "gender", "checked", "hint", "labeler"]


class InputError(Exception):
    pass


def key_of(r) -> tuple:
    return (r["video_id"], r["snapshot_id"], int(r["person_idx"]))


def read_csv(path) -> tuple:
    with open(path, encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        return list(rd), list(rd.fieldnames or [])


def labeler_name(gold_path) -> str:
    stem = Path(gold_path).stem
    return stem[len("gold_people_"):] if stem.startswith("gold_people_") else stem


def load_vlm_gender(pred_path) -> dict:
    """flat jsonl промпта E -> {key: (crop_id, gender)}. Строка не ok или с чужим значением: подсказки нет."""
    out = {}
    with open(pred_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            g = r.get("gender")
            if r.get("status") == "ok" and g in VALUES:
                out[key_of(r)] = (r.get("crop_id", ""), g)
    if not out:
        raise InputError(f"в {pred_path} нет ответов с полем gender: нужен прогон `run_predictions.py crops --variant E`")
    return out


def find_images(index_globs, root=ROOT) -> dict:
    """Индексы кропов Арай -> {key: Path к кропу целого человека}. Берётся то, что реально лежит на диске."""
    from eval.bench_common import load_crops_index
    out = {}
    for pat in index_globs:
        for p in sorted(root.glob(pat)):
            data = json.loads(p.read_text(encoding="utf-8"))
            items = data.get("crops", []) if isinstance(data, dict) else data
            for vid in sorted({it.get("video_id") for it in items if it.get("video_id")}):
                for k, v in load_crops_index(p, vid).items():
                    cp = Path(v["crop_path"])
                    if not cp.is_absolute():
                        cp = root / cp
                    if cp.is_file():
                        out[k] = cp.resolve()
    return out


def check_out_dir(out_dir: Path, allow_unignored: bool) -> None:
    """Страница ссылается на кропы людей: внутри репо разрешена только игнорируемая папка data/."""
    out_dir = out_dir.resolve()
    try:
        rel = out_dir.relative_to(ROOT)
    except ValueError:
        return
    if rel.parts and rel.parts[0] == "data":  # data/* в .gitignore
        return
    if not allow_unignored:
        raise InputError(f"{out_dir} внутри репозитория и не в data/: страница ссылается на кропы людей, держи её в data/ "
                         "или вне репо (или --allow-in-repo)")


def build_review_rows(gold_path, vlm: dict, blind: bool) -> list:
    rows, _ = read_csv(gold_path)
    lab = labeler_name(gold_path)
    out = []
    for r in sorted(rows, key=key_of):
        k = key_of(r)
        crop_id, g = vlm.get(k, ("", ""))
        out.append({"video_id": k[0], "snapshot_id": k[1], "person_idx": k[2], "crop_id": crop_id, "vlm_gender": g,
                    "gender": "" if blind else g, "checked": 0, "hint": "blind" if blind else "vlm", "labeler": lab})
    return out


def write_review_csv(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, REVIEW_COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


HTML = """<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>Проверка гендера: __LAB__</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;display:flex;height:100vh}
#img{flex:1;display:flex;align-items:center;justify-content:center;background:#222}
#img img{max-width:100%;max-height:100vh}
#side{width:340px;padding:16px;overflow:auto;border-left:1px solid #ccc}
button{font-size:16px;margin:3px;padding:8px 12px;cursor:pointer}
button.on{background:#2a7;color:#fff}
.hint{color:#666;font-size:13px}
#msg{color:#b00}
</style></head><body>
<div id="img"><img id="im" alt="кроп"></div>
<div id="side">
<h3>Гендер: __LAB__</h3>
<div class="hint">Воспринимаемый внешний признак по кропу. unknown = по кропу не определить (спиной, мелкий, перекрыт).<br>
Режим: <b>__MODE__</b>. Клавиши: m, f, u; &rarr; или Enter: дальше; &larr;: назад.</div>
<p id="pos"></p><p id="vlm"></p>
<div id="btns"></div>
<p><button onclick="go(-1)">&larr; назад</button><button onclick="go(1)">дальше &rarr;</button></p>
<p><label><input type="checkbox" id="onlyun" onchange="render()"> только непросмотренные</label></p>
<p id="stat"></p>
<p><button onclick="dl()">Скачать CSV</button>
<button onclick="document.getElementById('up').click()">Загрузить CSV</button>
<input type="file" id="up" accept=".csv" style="display:none" onchange="load(this.files[0])"></p>
<p id="msg"></p>
<div class="hint">Прогресс сохраняется в этом браузере. Скачай CSV в конце и после пауз: файл потом идёт в eval.gender_review merge.
Кропы читаются локально с диска и никуда не отправляются.</div>
</div>
<script>
const LAB="__LAB__", KEY="gender_review_"+LAB, BLIND=__BLIND__, V=["male","female","unknown"];
const D=__DATA__;
const HEAD=__COLS__;
let i=0;
try{const s=JSON.parse(localStorage.getItem(KEY)||"null"); if(s&&s.length===D.length){s.forEach((x,j)=>{D[j].gender=x.g;D[j].checked=x.c});}}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify(D.map(d=>({g:d.gender,c:d.checked}))));}catch(e){}}
function vis(){return D.map((d,j)=>j).filter(j=>!document.getElementById('onlyun').checked||!D[j].checked);}
function set(g){D[i].gender=g;D[i].checked=1;save();render();}
function go(s){if(D[i].gender)D[i].checked=1;save();const v=vis();let p=v.indexOf(i);
 if(p<0){i=v.length?v[0]:i;}else{p=Math.max(0,Math.min(v.length-1,p+s));i=v[p];}render();}
function render(){const d=D[i];document.getElementById('im').src=d.src;
 document.getElementById('pos').textContent=(i+1)+" / "+D.length+"   "+d.crop_id+" ("+d.snapshot_id+")";
 document.getElementById('vlm').textContent=BLIND?"Подсказки VLM нет (слепой режим)":"Предположение VLM: "+(d.vlm_gender||"нет ответа");
 const b=document.getElementById('btns');b.innerHTML="";
 V.forEach(g=>{const x=document.createElement('button');x.textContent=g;if(d.gender===g)x.className="on";x.onclick=()=>set(g);b.appendChild(x);});
 const ch=D.filter(x=>x.checked).length, chg=D.filter(x=>!BLIND&&x.vlm_gender&&x.gender&&x.gender!==x.vlm_gender).length;
 document.getElementById('stat').textContent="просмотрено "+ch+" из "+D.length+(BLIND?"":", изменено относительно VLM: "+chg)+", без значения: "+D.filter(x=>!x.gender).length;}
function dl(){const empty=D.filter(x=>!x.gender).length;document.getElementById('msg').textContent=empty?("Внимание: "+empty+" без значения, слияние их не примет"):"";
 const rows=[HEAD.join(",")].concat(D.map(d=>HEAD.map(h=>d[h]===undefined?"":d[h]).join(",")));
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([rows.join("\\n")+"\\n"],{type:"text/csv"}));a.download="gender_review_"+LAB+".csv";a.click();}
function load(f){const r=new FileReader();r.onload=()=>{const L=r.result.replace(/\\r/g,"").trim().split("\\n"),H=L[0].split(",");
 const m={};L.slice(1).forEach(l=>{const c=l.split(",");const o={};H.forEach((h,j)=>o[h]=c[j]);m[o.video_id+"|"+o.snapshot_id+"|"+o.person_idx]=o;});
 let n=0;D.forEach(d=>{const o=m[d.video_id+"|"+d.snapshot_id+"|"+d.person_idx];if(o){d.gender=o.gender;d.checked=+o.checked||0;n++;}});
 save();render();document.getElementById('msg').textContent="Загружено строк: "+n;};r.readAsText(f);}
document.addEventListener('keydown',e=>{if(e.key==='m')set('male');else if(e.key==='f')set('female');else if(e.key==='u')set('unknown');
 else if(e.key==='ArrowRight'||e.key==='Enter')go(1);else if(e.key==='ArrowLeft')go(-1);});
render();
</script></body></html>"""


def write_html(path, rows, images: dict, blind: bool) -> None:
    """Пути к кропам в странице относительные (от папки страницы): работает на любом компьютере с той же раскладкой репо."""
    data = []
    for r in rows:
        rel = os.path.relpath(images[key_of(r)], Path(path).resolve().parent).replace(os.sep, "/")
        data.append({**r, "src": rel})
    lab = rows[0]["labeler"] if rows else "?"
    html = (HTML.replace("__LAB__", lab).replace("__MODE__", "слепой, без подсказки VLM" if blind else "с подсказкой VLM")
            .replace("__BLIND__", "true" if blind else "false").replace("__COLS__", json.dumps(REVIEW_COLS))
            .replace("__DATA__", json.dumps(data, ensure_ascii=False)))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(html, encoding="utf-8")


def stamp() -> str:
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def prepare(pred, gold_glob, out_dir, index_globs, only=None, blind=False, allow_in_repo=False) -> list:
    out_dir = Path(out_dir)
    check_out_dir(out_dir if out_dir.is_absolute() else ROOT / out_dir, allow_in_repo)
    vlm = load_vlm_gender(pred)
    images = find_images(index_globs)
    gp = Path(gold_glob)
    golds = sorted(gp.parent.glob(gp.name)) if gp.is_absolute() else sorted(ROOT.glob(gold_glob))
    if only:
        golds = [g for g in golds if labeler_name(g) in only]
    if not golds:
        raise InputError(f"нет файлов разметки по маске {gold_glob}")
    made = []
    for g in golds:
        rows = build_review_rows(g, vlm, blind)
        miss_img = [r["crop_id"] or r["snapshot_id"] for r in rows if key_of(r) not in images]
        if miss_img:
            raise InputError(f"{g.name}: нет файла кропа для {len(miss_img)} объектов (первые: {miss_img[:3]}). "
                             "Проверь, что кропы лежат в data/video*/crops/full/ и индексы в arai_data/")
        miss_vlm = sum(1 for r in rows if not r["vlm_gender"])
        lab = labeler_name(g)
        csv_p, html_p = out_dir / f"gender_review_{lab}.csv", out_dir / f"gender_review_{lab}.html"
        for p in (csv_p, html_p):
            if p.exists():
                shutil.copy2(p, p.with_name(p.name + ".bak_" + stamp()))
        write_review_csv(csv_p, rows)
        write_html(html_p, rows, images, blind)
        made.append((lab, len(rows), miss_vlm, html_p, csv_p))
    return made


def merge(review_path, gold_path, out_dir, require_checked=False, allow_partial=False) -> dict:
    rows, fields = read_csv(gold_path)
    rev, rfields = read_csv(review_path)
    for c in ("video_id", "snapshot_id", "person_idx", "gender"):
        if c not in rfields:
            raise InputError(f"в {review_path} нет колонки {c}")
    out_dir = Path(out_dir)
    if out_dir.resolve() == Path(gold_path).resolve().parent:
        raise InputError("копия не должна лежать рядом с исходной разметкой (исходные gold_people_*.csv не трогаем)")
    rmap, bad, dup = {}, [], []
    for r in rev:
        k = key_of(r)
        g = (r.get("gender") or "").strip()
        if k in rmap:
            dup.append(k)
        if g and g not in VALUES:
            bad.append((k, g))
        rmap[k] = {"gender": g, "checked": str(r.get("checked", "")).strip(), "hint": (r.get("hint") or "").strip()}
    if bad:
        raise InputError(f"недопустимые значения gender (нужны {'/'.join(VALUES)}): {bad[:5]}")
    if dup:
        raise InputError(f"повторы ключей в файле проверки: {dup[:3]}")
    gold_keys = {key_of(r) for r in rows}
    extra = sorted(set(rmap) - gold_keys)
    if extra:
        raise InputError(f"в файле проверки есть объекты, которых нет в {Path(gold_path).name}: {extra[:3]}")
    empty = [k for k in gold_keys if not rmap.get(k, {}).get("gender")]
    if empty and not allow_partial:
        raise InputError(f"{len(empty)} объектов без значения gender (первые: {sorted(empty)[:3]}). "
                         "Доразметь или добавь --allow-partial (тогда в копии они останутся пустыми)")
    unchecked = [k for k in gold_keys if rmap.get(k, {}).get("checked") not in ("1", "True", "true")]
    if unchecked and require_checked:
        raise InputError(f"{len(unchecked)} объектов не просмотрены (checked=0)")
    hints = {v["hint"] for v in rmap.values() if v["hint"]}
    new_fields = [f for f in fields if f not in ("gender", "gender_hint")] + ["gender", "gender_hint"]
    out_rows = []
    for r in rows:
        v = rmap.get(key_of(r), {})
        out_rows.append({**r, "gender": v.get("gender", ""), "gender_hint": v.get("hint", "")})
    dest = out_dir / Path(gold_path).name
    out_dir.mkdir(parents=True, exist_ok=True)
    backup = None
    if dest.exists():
        backup = dest.with_name(dest.name + ".bak_" + stamp())
        shutil.copy2(dest, backup)
    with open(dest, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, new_fields, lineterminator="\n")
        w.writeheader()
        w.writerows(out_rows)
    changed = sum(1 for r in rev if r.get("vlm_gender") and r.get("gender") and r["gender"] != r["vlm_gender"])
    return {"dest": dest, "backup": backup, "n": len(out_rows), "empty": len(empty), "unchecked": len(unchecked),
            "changed": changed, "hints": sorted(hints)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--pred", required=True, help="flat jsonl прогона промпта E")
    p.add_argument("--gold", default="eval/gold_real/gold_people_*.csv")
    p.add_argument("--out-dir", default="data/gender_review")
    p.add_argument("--crops-index", nargs="+", default=["arai_data/video*/video*_crops_index.json"])
    p.add_argument("--only", nargs="*", help="имена разметчиков (saniya aigerim aray)")
    p.add_argument("--blind", action="store_true", help="не показывать подсказку VLM, gender по умолчанию пустой")
    p.add_argument("--allow-in-repo", action="store_true")
    m = sub.add_parser("merge")
    m.add_argument("--review", required=True)
    m.add_argument("--gold", required=True, help="исходный gold_people_<имя>.csv (не меняется)")
    m.add_argument("--out-dir", default="eval/gold_real_gender")
    m.add_argument("--require-checked", action="store_true")
    m.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args()
    try:
        if a.cmd == "prepare":
            for lab, n, miss, html_p, csv_p in prepare(a.pred, a.gold, a.out_dir, a.crops_index, a.only, a.blind, a.allow_in_repo):
                print(f"{lab}: {n} кропов, без ответа VLM {miss}\n  страница: {html_p}\n  CSV:      {csv_p}")
        else:
            r = merge(a.review, a.gold, a.out_dir, a.require_checked, a.allow_partial)
            print(f"записано: {r['dest']} ({r['n']} строк); резерв: {r['backup'] or 'не нужен'}")
            print(f"без значения: {r['empty']}, не просмотрено: {r['unchecked']}, изменено относительно VLM: {r['changed']}, режим: {r['hints']}")
            if r["unchecked"]:
                print("ВНИМАНИЕ: есть непросмотренные кропы, значение по умолчанию (подсказка VLM) принято без проверки.")
    except InputError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
