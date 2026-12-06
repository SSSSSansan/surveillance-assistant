"""Ручная проверка самих псевдо-меток train_v2 (раздел 12 плана): оценить их точность на размеченном подмножестве.

Три шага (из корня репозитория):
  1. sample    выборка ~100 кропов с квотами по классам, split и hard (только там, где модели согласны хотя бы по одному
               полю, без кропов MEVA-теста), делится на «свои» кропы каждого разметчика и общие для всех. Делает один человек
               (у кого есть data/pseudo_labels/train_v2/pseudo_labels_train.csv), результат eval/pseudo_review/sample.csv
               идёт в репо: только id, пути и атрибуты, без картинок.
                 python -m eval.pseudo_review sample --labels data/pseudo_labels/train_v2/pseudo_labels_train.csv
  2. prepare   каждый разметчик у себя делает свою HTML-страницу (кроп + подсказка + выпадающие списки), всё офлайн:
                 python -m eval.pseudo_review prepare --only saniya
               Нужны только sample.csv из репо и кропы data/train_v2/<video_id>/crops/full/ (файлов меток не нужно).
               Страница: data/pseudo_review/pseudo_review_<имя>.html; «Скачать CSV» сохраняет pseudo_review_<имя>.csv.
               --blind: без подсказки (псевдо-меток на странице нет, поля пустые).
  3. evaluate  точность псевдо-меток по полям и классам, интервалы Уилсона, согласие разметчиков, какие классы брать в обучение:
                 python -m eval.pseudo_review evaluate --reviews "eval/pseudo_review/pseudo_review_*.csv" \
                     --out-md eval/results/pseudo_review.md
ЭФФЕКТ ЯКОРЯ: на странице по умолчанию стоят псевдо-метки (колонка hint = pseudo), человек правит только ошибки, поэтому точность
и согласие разметчиков могут быть завышены. Выборка стратифицированная: общая точность по ней НЕ оценка по всей выборке train_v2,
надёжны только оценки по классам и (с интервалами) по полям на размеченном подмножестве.
Приватность: в CSV и md только id, пути и атрибуты; картинки и имена не копируются.
"""
import argparse
import csv
import datetime
import glob
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ("color", "type", "gender")
COLORS = ("red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white", "gray", "beige",
          "multicolor", "unknown", "other")
TYPES = ("jacket", "coat", "hoodie", "sweater", "t-shirt", "shirt", "unknown", "other")  # словарь эталона + other (vest, dress, uniform...)
GENDERS = ("male", "female", "unknown")
VOCAB = {"color": COLORS, "type": TYPES, "gender": GENDERS}
KEY_CLASSES = {("color", "red"), ("color", "blue"), ("color", "gray"), ("color", "black"), ("type", "hoodie"), ("type", "coat"),
               ("type", "vest"), ("type", "jacket"), ("gender", "unknown")}
LABELERS = ("saniya", "aigerim", "aray")
SAMPLE_COLS = ["video_id", "crop_id", "snapshot_id", "person_idx", "split", "hard", "flag_edge", "flag_overlap", "flag_small",
               "full_path", "pseudo_color", "pseudo_type", "pseudo_gender", "assigned"]
REVIEW_COLS = ["video_id", "crop_id", "snapshot_id", "person_idx", "split", "hard", "pseudo_color", "pseudo_type", "pseudo_gender",
               "color", "type", "type_note", "gender", "checked", "hint", "common", "labeler"]


class InputError(Exception):
    pass


def key_of(r) -> tuple:
    return (r["video_id"], r["snapshot_id"], int(r["person_idx"]))


def read_csv(path) -> list:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, cols) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def stamp() -> str:
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def backup(path) -> None:
    p = Path(path)
    if p.exists():
        shutil.copy2(p, p.with_name(p.name + ".bak_" + stamp()))


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return max(0.0, c - h), min(1.0, c + h)


def kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] / n * cb[c] / n for c in set(ca) | set(cb))
    return (1.0 if po == 1.0 else 0.0) if pe >= 1.0 else (po - pe) / (1 - pe)


# ------------------------------------------------------------------ 1. выборка ---
def pick_stratified(pool, n, seed, key_min=8, class_min=4, split_min=30, hard_min=12):
    """pool: список dict с pseudo_color/type/gender, split, hard. -> (индексы выбранных, невыполненные квоты).
    Сначала редкие группы, внутри группы кроп, который закрывает больше недобранных групп; затем добор по балансу."""
    rnd = random.Random(seed)
    groups = defaultdict(set)
    for i, r in enumerate(pool):
        for f in FIELDS:
            if r[f"pseudo_{f}"]:
                groups[(f, r[f"pseudo_{f}"])].add(i)
        groups[("split", r["split"])].add(i)
        if str(r["hard"]) == "1":
            groups[("hard", "1")].add(i)
    quota = {}
    for g, idx in groups.items():
        q = split_min if g[0] == "split" else hard_min if g[0] == "hard" else key_min if g in KEY_CLASSES else class_min
        quota[g] = min(q, len(idx))
    by_item = defaultdict(list)
    for g, idx in groups.items():
        for i in idx:
            by_item[i].append(g)
    sel = set()
    cnt = Counter()

    def add(i):
        sel.add(i)
        for g in by_item[i]:
            cnt[g] += 1

    for g in sorted(groups, key=lambda x: (len(groups[x]), x)):
        while cnt[g] < quota[g] and len(sel) < n:
            cand = sorted(groups[g] - sel)
            score = {i: sum(1 for h in by_item[i] if cnt[h] < quota[h]) for i in cand}
            best = max(score.values())
            add(rnd.choice([i for i in cand if score[i] == best]))
    while len(sel) < n and len(sel) < len(pool):
        cand = sorted(set(range(len(pool))) - sel)
        score = {i: sum(1 / (1 + cnt[h]) for h in by_item[i]) for i in cand}
        best = max(score.values())
        add(rnd.choice([i for i in cand if abs(score[i] - best) < 1e-12]))
    unmet = {g: (cnt[g], quota[g]) for g in groups if cnt[g] < quota[g]}
    return sorted(sel), unmet


def assign(rows, labelers, n_common, seed):
    """-> rows с полем assigned: 'all' (общие) или имя. Свои кропы не пересекаются, поровну по split / hard / классам."""
    rnd = random.Random(seed + 1)
    idx = list(range(len(rows)))
    rnd.shuffle(idx)
    common = set(idx[:n_common])
    rest = sorted((i for i in idx if i not in common),
                  key=lambda i: (rows[i]["split"], rows[i]["hard"], rows[i]["pseudo_color"], rows[i]["pseudo_type"], rows[i]["pseudo_gender"], i))
    for j, i in enumerate(rest):
        rows[i]["assigned"] = labelers[j % len(labelers)]
    for i in common:
        rows[i]["assigned"] = "all"
    return rows


def sample(labels_csv, out_csv, index_json=None, seed=0, n_common=12, n_own=34, labelers=LABELERS, gold_glob="eval/gold_real/gold_people_*.csv",
           check_files=True, **quota) -> dict:
    rows = read_csv(labels_csv)
    from vlm.pseudo_labels import test_video_ids
    test = test_video_ids(gold_glob)
    pool = []
    paths = {}
    if index_json:
        for it in json.loads(Path(index_json).read_text(encoding="utf-8")):
            paths[(it["video_id"], it["snapshot_id"], int(it["person_idx"]))] = it.get("full_path", "")
    for r in rows:
        if r["video_id"] in test:
            continue  # кропы MEVA-теста сюда не попадают
        if r["split"] not in ("train", "val"):
            continue
        agreed = {f: (r[f] if str(r[f"{f}_agreed"]) == "1" else "") for f in FIELDS}
        if not any(agreed.values()):
            continue
        fp = r.get("full_path") or paths.get(key_of(r), "")
        pool.append({"video_id": r["video_id"], "crop_id": r["crop_id"], "snapshot_id": r["snapshot_id"], "person_idx": r["person_idx"],
                     "split": r["split"], "hard": int(r["hard"] or 0), "flag_edge": r.get("flag_edge", 0), "flag_overlap": r.get("flag_overlap", 0),
                     "flag_small": r.get("flag_small", 0), "full_path": fp, **{f"pseudo_{f}": agreed[f] for f in FIELDS}})
    n_total = n_common + n_own * len(labelers)
    if len(pool) < n_total:
        raise InputError(f"в пуле {len(pool)} кропов, нужно {n_total}")
    if check_files:
        miss = [p["crop_id"] for p in pool if not p["full_path"] or not (ROOT / p["full_path"]).is_file()]
        if miss and index_json is None and any(not p["full_path"] for p in pool):
            raise InputError("в файле меток нет путей к кропам: передай --index data/train_v2/train_crops_index.json")
    chosen, unmet = pick_stratified(pool, n_total, seed, quota.get("key_min", 8), quota.get("class_min", 4),
                                    quota.get("split_min", 30), quota.get("hard_min", 12))
    sel = [pool[i] for i in chosen]
    if check_files:
        miss = [r["crop_id"] for r in sel if not r["full_path"] or not (ROOT / r["full_path"]).is_file()]
        if miss:
            raise InputError(f"нет файлов кропов для {len(miss)} выбранных (например {miss[:3]}): кропы должны лежать в data/train_v2/")
    sel = assign(sel, list(labelers), n_common, seed)
    sel.sort(key=lambda r: (r["assigned"] != "all", r["assigned"], r["split"], r["video_id"], r["snapshot_id"], int(r["person_idx"])))
    backup(out_csv)
    write_csv(out_csv, sel, SAMPLE_COLS)
    return {"rows": sel, "unmet": unmet, "pool": len(pool)}


def sample_md(res, seed) -> str:
    rows = res["rows"]
    out = [f"Выборка: {len(rows)} кропов из пула {res['pool']} (seed {seed}); общих {sum(1 for r in rows if r['assigned'] == 'all')}, "
           f"своих по {Counter(r['assigned'] for r in rows if r['assigned'] != 'all')}.",
           f"split: {dict(Counter(r['split'] for r in rows))}; hard: {sum(1 for r in rows if str(r['hard']) == '1')}"]
    for f in FIELDS:
        out.append(f"{f}: " + ", ".join(f"{k} {v}" for k, v in Counter(r[f'pseudo_{f}'] for r in rows if r[f'pseudo_{f}']).most_common()))
    if res["unmet"]:
        out.append("Не добрано по квотам: " + ", ".join(f"{g[0]}={g[1]} {a}/{b}" for g, (a, b) in sorted(res["unmet"].items())))
    return "\n".join(out)


# ------------------------------------------------------------------ 2. страница ---
HTML = """<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>Проверка псевдо-меток: __LAB__</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;display:flex;height:100vh}
#img{flex:1;display:flex;align-items:center;justify-content:center;background:#222}
#img img{max-width:100%;max-height:100vh}
#side{width:360px;padding:16px;overflow:auto;border-left:1px solid #ccc}
button,select,input[type=text]{font-size:15px;margin:3px;padding:6px 8px}
button.on{background:#2a7;color:#fff}
.hint{color:#666;font-size:13px} label{display:block;margin-top:8px;font-weight:600} #msg{color:#b00}
</style></head><body>
<div id="img"><img id="im" alt="кроп"></div>
<div id="side">
<h3>Псевдо-метки: __LAB__</h3>
<div class="hint">Проверь цвет верхней одежды, тип и воспринимаемый внешний признак (гендер) по кропу. Режим: <b>__MODE__</b>.
unknown = по кропу не определить. other = другой тип или цвет (напиши какой в примечании: vest, dress, uniform...).
Клавиши: m / f / u для гендера (когда курсор не в поле), &rarr; или Enter: дальше, &larr;: назад.</div>
<p id="pos"></p><p id="hint"></p>
<label>Цвет</label><select id="color"></select>
<label>Тип</label><select id="type"></select>
<div id="notebox" style="display:none"><label>Какой именно тип (other)</label><input type="text" id="note" maxlength="30"></div>
<label>Гендер</label><div id="gbtns"></div>
<p><button onclick="go(-1)">&larr; назад</button><button onclick="go(1)">дальше &rarr;</button></p>
<p><label style="font-weight:400"><input type="checkbox" id="onlyun" onchange="render()"> только неоконченные</label></p>
<p id="stat"></p>
<p><button onclick="dl()">Скачать CSV</button><button onclick="document.getElementById('up').click()">Загрузить CSV</button>
<input type="file" id="up" accept=".csv" style="display:none" onchange="load(this.files[0])"></p>
<p id="msg"></p>
<div class="hint">Прогресс сохраняется в этом браузере. Скачай CSV в конце и после пауз. Кропы читаются с диска и никуда не отправляются.</div>
</div>
<script>
const LAB="__LAB__", KEY="pseudo_review_"+LAB+"_"+"__SEED__", BLIND=__BLIND__;
const OPT={color:__COLORS__,type:__TYPES__,gender:__GENDERS__};
const D=__DATA__; const HEAD=__COLS__; let i=0;
try{const s=JSON.parse(localStorage.getItem(KEY)||"null"); if(s&&s.length===D.length){s.forEach((x,j)=>{D[j].color=x.c;D[j].type=x.t;D[j].gender=x.g;D[j].type_note=x.n;D[j].checked=x.k});}}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify(D.map(d=>({c:d.color,t:d.type,g:d.gender,n:d.type_note,k:d.checked}))));}catch(e){}}
function done(d){return d.color&&d.type&&d.gender;}
function vis(){return D.map((d,j)=>j).filter(j=>!document.getElementById('onlyun').checked||!(D[j].checked&&done(D[j])));}
function fill(id,vals){const s=document.getElementById(id);s.innerHTML='<option value="">—</option>'+vals.map(v=>'<option>'+v+'</option>').join('');}
fill('color',OPT.color);fill('type',OPT.type);
document.getElementById('color').onchange=e=>{D[i].color=e.target.value;save();render();};
document.getElementById('type').onchange=e=>{D[i].type=e.target.value;if(e.target.value!=='other')D[i].type_note='';save();render();};
document.getElementById('note').oninput=e=>{D[i].type_note=e.target.value.replace(/[,\\n\\r]/g,' ');save();};
function setG(g){D[i].gender=g;save();render();}
function go(s){if(done(D[i]))D[i].checked=1;save();const v=vis();let p=v.indexOf(i);
 if(p<0){i=v.length?v[0]:i;}else{p=Math.max(0,Math.min(v.length-1,p+s));i=v[p];}render();}
function render(){const d=D[i];document.getElementById('im').src=d.src;
 document.getElementById('pos').textContent=(i+1)+" / "+D.length+"   "+d.crop_id+(d.common==="1"?"  (общий)":"");
 document.getElementById('hint').textContent=BLIND?"Подсказки нет (слепой режим)":"Подсказка (псевдо-метки): цвет "+(d.pseudo_color||"—")+", тип "+(d.pseudo_type||"—")+", гендер "+(d.pseudo_gender||"—")+" (— : модели не согласны, ответ пустой)";
 document.getElementById('color').value=d.color;document.getElementById('type').value=d.type;
 document.getElementById('notebox').style.display=d.type==='other'?'block':'none';document.getElementById('note').value=d.type_note||'';
 const b=document.getElementById('gbtns');b.innerHTML="";
 OPT.gender.forEach(g=>{const x=document.createElement('button');x.textContent=g;if(d.gender===g)x.className="on";x.onclick=()=>setG(g);b.appendChild(x);});
 document.getElementById('stat').textContent="закончено "+D.filter(x=>x.checked&&done(x)).length+" из "+D.length+", с пустыми полями: "+D.filter(x=>!done(x)).length;}
function dl(){const empty=D.filter(x=>!done(x)).length;document.getElementById('msg').textContent=empty?("Внимание: "+empty+" кропов с пустыми полями, оценка их не примет"):"";
 const rows=[HEAD.join(",")].concat(D.map(d=>HEAD.map(h=>d[h]===undefined?"":d[h]).join(",")));
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([rows.join("\\n")+"\\n"],{type:"text/csv"}));a.download="pseudo_review_"+LAB+".csv";a.click();}
function load(f){const r=new FileReader();r.onload=()=>{const L=r.result.replace(/\\r/g,"").trim().split("\\n"),H=L[0].split(",");
 const m={};L.slice(1).forEach(l=>{const c=l.split(",");const o={};H.forEach((h,j)=>o[h]=c[j]);m[o.video_id+"|"+o.snapshot_id+"|"+o.person_idx]=o;});
 let n=0;D.forEach(d=>{const o=m[d.video_id+"|"+d.snapshot_id+"|"+d.person_idx];if(o){d.color=o.color||"";d.type=o.type||"";d.type_note=o.type_note||"";d.gender=o.gender||"";d.checked=+o.checked||0;n++;}});
 save();render();document.getElementById('msg').textContent="Загружено строк: "+n;};r.readAsText(f);}
document.addEventListener('keydown',e=>{const t=(e.target.tagName||'').toLowerCase();if(t==='input'||t==='select'||t==='textarea')return;
 if(e.key==='m')setG('male');else if(e.key==='f')setG('female');else if(e.key==='u')setG('unknown');
 else if(e.key==='ArrowRight'||e.key==='Enter')go(1);else if(e.key==='ArrowLeft')go(-1);});
render();
</script></body></html>"""


def review_rows_for(rows, labeler, blind, seed):
    mine = [r for r in rows if r["assigned"] in (labeler, "all")]
    rnd = random.Random(f"{seed}-{labeler}")
    rnd.shuffle(mine)  # общие кропы не идут одним блоком
    out = []
    for r in mine:
        pc, pt, pg = r["pseudo_color"], r["pseudo_type"], r["pseudo_gender"]
        out.append({**{k: r[k] for k in ("video_id", "crop_id", "snapshot_id", "person_idx", "split", "hard")},
                    "pseudo_color": pc, "pseudo_type": pt, "pseudo_gender": pg,
                    "color": "" if blind else (pc if pc in COLORS else ""),
                    "type": "" if blind else (pt if pt in TYPES else ("other" if pt else "")),
                    "type_note": "" if blind or not pt or pt in TYPES else pt,
                    "gender": "" if blind else pg, "checked": 0, "hint": "blind" if blind else "pseudo",
                    "common": "1" if r["assigned"] == "all" else "0", "labeler": labeler, "_src": r["full_path"]})
    return out


def check_out_dir(out_dir: Path, allow=False) -> None:
    out_dir = out_dir.resolve()
    try:
        rel = out_dir.relative_to(ROOT)
    except ValueError:
        return
    if rel.parts and rel.parts[0] == "data":
        return
    if not allow:
        raise InputError(f"{out_dir} внутри репозитория и не в data/: страница ссылается на кропы людей, держи её в data/ (или --allow-in-repo)")


def write_html(path, rows, blind, seed) -> None:
    data = []
    for r in rows:
        data.append({**{k: r[k] for k in REVIEW_COLS}, "src": os.path.relpath(ROOT / r["_src"], Path(path).resolve().parent).replace(os.sep, "/")})
    html = (HTML.replace("__LAB__", rows[0]["labeler"] if rows else "?").replace("__MODE__", "слепой, без подсказки" if blind else "с подсказкой (псевдо-метки)")
            .replace("__BLIND__", "true" if blind else "false").replace("__SEED__", str(seed)).replace("__COLS__", json.dumps(REVIEW_COLS))
            .replace("__COLORS__", json.dumps(COLORS)).replace("__TYPES__", json.dumps(TYPES)).replace("__GENDERS__", json.dumps(GENDERS))
            .replace("__DATA__", json.dumps(data, ensure_ascii=False)))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(html, encoding="utf-8")


def prepare(sample_csv, out_dir, only=None, blind=False, seed=0, allow_in_repo=False) -> list:
    out_dir = Path(out_dir)
    check_out_dir(out_dir if out_dir.is_absolute() else ROOT / out_dir, allow_in_repo)
    rows = read_csv(sample_csv)
    names = sorted({r["assigned"] for r in rows} - {"all"})
    todo = [n for n in names if not only or n in only]
    if only and set(only) - set(names):
        raise InputError(f"в {sample_csv} нет разметчика(ов) {sorted(set(only) - set(names))}; есть {names}")
    made = []
    for lab in todo:
        rr = review_rows_for(rows, lab, blind, seed)
        miss = [r["crop_id"] for r in rr if not (ROOT / r["_src"]).is_file()]
        if miss:
            raise InputError(f"{lab}: нет {len(miss)} файлов кропов (например {rr[0]['_src'] if not (ROOT / rr[0]['_src']).is_file() else miss[0]}). "
                             "Кропы должны лежать в data/train_v2/<video_id>/crops/full/ (их даёт Арай)")
        csv_p, html_p = out_dir / f"pseudo_review_{lab}.csv", out_dir / f"pseudo_review_{lab}.html"
        for p in (csv_p, html_p):
            backup(p)
        write_csv(csv_p, rr, REVIEW_COLS)
        write_html(html_p, rr, blind, seed)
        made.append((lab, len(rr), sum(1 for r in rr if r["common"] == "1"), html_p, csv_p))
    return made


# ------------------------------------------------------------------ 3. оценка ---
def load_reviews(globs, sample_rows) -> tuple:
    smap = {key_of(r): r for r in sample_rows}
    rev, warns = [], []
    files = [p for g in ([globs] if isinstance(globs, str) else globs) for p in sorted(glob.glob(g))]
    if not files:
        raise InputError(f"нет файлов проверки по {globs}")
    for fp in files:
        for r in read_csv(fp):
            k = key_of(r)
            if k not in smap:
                raise InputError(f"{fp}: кроп {k} не из sample.csv")
            lab = r.get("labeler") or Path(fp).stem.replace("pseudo_review_", "")
            if smap[k]["assigned"] not in (lab, "all"):
                warns.append(f"{lab}: кроп {r['crop_id']} назначен другому разметчику ({smap[k]['assigned']}), учтён")
            for f in FIELDS:
                v = (r.get(f) or "").strip()
                if v and v not in VOCAB[f]:
                    raise InputError(f"{fp}: недопустимое значение {f}={v!r} (нужны {', '.join(VOCAB[f])})")
            done = str(r.get("checked", "")).strip() in ("1", "True", "true") and all((r.get(f) or "").strip() for f in FIELDS)
            rev.append({"key": k, "labeler": lab, "done": done, "hint": (r.get("hint") or "").strip(),
                        **{f: (r.get(f) or "").strip() for f in FIELDS}, "type_note": (r.get("type_note") or "").strip().lower()})
    return rev, warns


def majority(vals):
    c = Counter(vals).most_common(2)
    if not c:
        return None
    if len(vals) == 1:
        return c[0][0]
    if len(c) > 1 and c[0][1] == c[1][1]:
        return None
    return c[0][0] if c[0][1] * 2 > len(vals) and c[0][1] >= 2 else None


def human_truth(rev) -> dict:
    """-> {key: {field: значение людей или None, 'n': число проверивших, 'note': примечание по типу}}. Один проверяющий: его значение;
    несколько: строгое большинство (не меньше двух), иначе спор (None)."""
    by = defaultdict(list)
    for r in rev:
        if r["done"]:
            by[r["key"]].append(r)
    out = {}
    for k, rs in by.items():
        d = {"n": len(rs)}
        for f in FIELDS:
            d[f] = majority([r[f] for r in rs])
        notes = [r["type_note"] for r in rs if r["type"] == "other" and r["type_note"]]
        d["note"] = Counter(notes).most_common(1)[0][0] if notes else ""
        out[k] = d
    return out


def is_correct(field, pseudo, human, note="") -> bool:
    """Псевдо-метка вне словаря (vest, dress, uniform...) верна, если человек выбрал other и примечание пустое или то же слово."""
    if field in ("color", "type") and pseudo not in VOCAB[field]:
        return human == "other" and note in ("", pseudo.lower())
    return human == pseudo


def accuracy_tables(sample_rows, truth) -> dict:
    """По полю: список записей {key, pseudo, human, ok, split, hard}; только кропы с согласной псевдо-меткой и итогом людей."""
    out = {}
    for f in FIELDS:
        recs = []
        for r in sample_rows:
            k = key_of(r)
            ps = r[f"pseudo_{f}"]
            t = truth.get(k)
            if not ps or t is None or t[f] is None:
                continue
            recs.append({"key": k, "pseudo": ps, "human": t[f], "ok": is_correct(f, ps, t[f], t["note"] if f == "type" else ""),
                         "split": r["split"], "hard": int(r["hard"] or 0)})
        out[f] = recs
    return out


def verdict(k, n, thr, min_n):
    lo, hi = wilson(k, n)
    if n < min_n:
        return "мало данных (нужна доразметка или решение)"
    if lo >= thr:
        return "можно брать"
    if hi < thr:
        return "не брать"
    return "сомнительно (интервал накрывает порог)"


def agreement(rev) -> dict:
    """Согласие на общих кропах: по парам разметчиков (% и каппа) и все вместе. Берутся только законченные кропы."""
    byk = defaultdict(dict)
    for r in rev:
        if r["done"]:
            byk[r["key"]][r["labeler"]] = r
    common = {k: v for k, v in byk.items() if len(v) >= 2}
    labs = sorted({lab for v in common.values() for lab in v})
    out = {"pairs": [], "all": []}
    for f in FIELDS:
        for i, a in enumerate(labs):
            for b in labs[i + 1:]:
                ks = [k for k, v in common.items() if a in v and b in v]
                x, y = [common[k][a][f] for k in ks], [common[k][b][f] for k in ks]
                out["pairs"].append((f"{a} vs {b}", f, len(ks), sum(1 for p, q in zip(x, y) if p == q) / len(ks) if ks else float("nan"), kappa(x, y)))
        full = [v for v in common.values() if len(v) == len(labs)]
        out["all"].append((f, len(full), sum(1 for v in full if len({r[f] for r in v.values()}) == 1) / len(full) if full else float("nan")))
    out["n_common"] = len(common)
    return out


def md_table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def pct(k, n):
    if n == 0:
        return "n/a"
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.1f} % [{100 * lo:.1f}; {100 * hi:.1f}] ({k}/{n})"


def weights_from_labels(labels_csv) -> dict:
    """Доля класса среди согласных меток во всём train_v2: для пост-стратифицированной оценки поля."""
    w = {}
    if not labels_csv or not Path(labels_csv).is_file():
        return w
    rows = read_csv(labels_csv)
    for f in FIELDS:
        c = Counter(r[f] for r in rows if str(r[f"{f}_agreed"]) == "1")
        n = sum(c.values())
        w[f] = {k: v / n for k, v in c.items()} if n else {}
    return w


def evaluate(sample_csv, review_globs, thr=0.80, min_n=8, labels_csv=None) -> tuple:
    srows = read_csv(sample_csv)
    rev, warns = load_reviews(review_globs, srows)
    truth = human_truth(rev)
    tabs = accuracy_tables(srows, truth)
    ag = agreement(rev)
    wt = weights_from_labels(labels_csv)
    hints = Counter(r["hint"] or "нет данных" for r in rev)
    n_done = sum(1 for r in srows if key_of(r) in truth)
    md = ["# Ручная проверка псевдо-меток train_v2", "",
          f"Кропов в выборке: {len(srows)}, проверено (все три поля заполнены): {n_done}. Файлов проверки: {len({r['labeler'] for r in rev})}. "
          f"Режим (hint): {dict(hints)}.", "",
          "**Оговорки.** (1) Разметчики видели подсказку = псевдо-метки и правили только ошибки: точность и согласие могут быть завышены "
          "(эффект якоря). (2) Выборка стратифицирована по классам, split и hard, поэтому общая точность по выборке не равна точности на всём train_v2; "
          "надёжны оценки по классам и интервалы. (3) Кропы с согласной псевдо-меткой, где люди разошлись, в оценку не входят. "
          "(4) Выборка небольшая: интервалы широкие, перенос на невыбранные кропы не гарантирован.", ""]
    for w in warns:
        md.append(f"- ВНИМАНИЕ: {w}")
    for f in FIELDS:
        recs = tabs[f]
        k, n = sum(r["ok"] for r in recs), len(recs)
        md += [f"## {f}", "", f"Точность псевдо-метки среди проверенных кропов с согласными моделями: {pct(k, n)}."]
        if wt.get(f) and n:
            byc = defaultdict(lambda: [0, 0])
            for r in recs:
                byc[r["pseudo"]][0] += r["ok"]
                byc[r["pseudo"]][1] += 1
            cover = sum(wt[f].get(c, 0) for c in byc)
            est = sum(wt[f].get(c, 0) * a / b for c, (a, b) in byc.items()) / cover if cover else float("nan")
            md.append(f"Оценка с весами долей классов во всём train_v2 (точечная, без интервала; классы в выборке покрывают {100 * cover:.1f} % меток): {100 * est:.1f} %.")
        md += ["", "По split и hard:", "", md_table(["группа", "точность"], [
            [f"split {s}", pct(sum(r['ok'] for r in recs if r['split'] == s), sum(1 for r in recs if r['split'] == s))] for s in ("train", "val")]
            + [["hard", pct(sum(r["ok"] for r in recs if r["hard"]), sum(1 for r in recs if r["hard"]))],
               ["не hard", pct(sum(r["ok"] for r in recs if not r["hard"]), sum(1 for r in recs if not r["hard"]))]]), "",
            "По классам псевдо-метки (решение: порог по нижней границе интервала):", ""]
        classes = sorted({r["pseudo"] for r in recs}, key=lambda c: (-sum(1 for r in recs if r["pseudo"] == c), c))
        rows = []
        for c in classes:
            cr = [r for r in recs if r["pseudo"] == c]
            kk, nn = sum(r["ok"] for r in cr), len(cr)
            wrong = Counter(r["human"] for r in cr if not r["ok"]).most_common(3)
            rows.append([c, pct(kk, nn), verdict(kk, nn, thr, min_n), ", ".join(f"{h} {v}" for h, v in wrong) or "—"])
        md += [md_table(["класс", "точность [95 %]", "вывод", "чем люди исправили (топ)"], rows), ""]
    md += [f"## Согласие разметчиков на общих кропах ({ag['n_common']} кропов)", ""]
    if ag["pairs"]:
        md += [md_table(["пара", "поле", "общих", "% совпадений", "каппа Коэна"],
                        [[a, f, n, f"{100 * p:.1f}" if n else "n/a", f"{kp:.3f}" if n else "n/a"] for a, f, n, p, kp in ag["pairs"]]), "",
               md_table(["поле", "кропов у всех", "все согласны, %"], [[f, n, f"{100 * p:.1f}" if n else "n/a"] for f, n, p in ag["all"]]), ""]
    else:
        md += ["Нет кропов, проверенных двумя и более разметчиками.", ""]
    md += [f"## Какие классы можно брать в обучение (порог: нижняя граница 95 % интервала >= {thr:.2f}, не меньше {min_n} проверенных кропов)", ""]
    for f in FIELDS:
        by = defaultdict(list)
        for r in tabs[f]:
            by[r["pseudo"]].append(r["ok"])
        verd = defaultdict(list)
        for c, v in by.items():
            verd[verdict(sum(v), len(v), thr, min_n)].append(c)
        md.append(f"- **{f}**: " + "; ".join(f"{v}: {', '.join(sorted(cs))}" for v, cs in sorted(verd.items())) if verd else f"- **{f}**: нет данных")
    md += ["", "Порог и минимальное число кропов в классе `[решить]`: их задаёт руководитель; здесь они только правило отбора по данным. "
           "Классы без проверенных кропов в таблицу не попали (классов вне выборки нет данных).", ""]
    return "\n".join(md) + "\n", {"tabs": tabs, "agreement": ag, "truth": truth, "warns": warns}


# ------------------------------------------------------------------ CLI ---
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--labels", default="data/pseudo_labels/train_v2/pseudo_labels_train.csv")
    s.add_argument("--index", default="data/train_v2/train_crops_index.json")
    s.add_argument("--out", default="eval/pseudo_review/sample.csv")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--n-own", type=int, default=34)
    s.add_argument("--n-common", type=int, default=12)
    s.add_argument("--gold", default="eval/gold_real/gold_people_*.csv", help="video_id этих файлов = MEVA-тест, из выборки исключаются")
    p = sub.add_parser("prepare")
    p.add_argument("--sample", default="eval/pseudo_review/sample.csv")
    p.add_argument("--out-dir", default="data/pseudo_review")
    p.add_argument("--only", nargs="*", help="saniya aigerim aray")
    p.add_argument("--blind", action="store_true")
    p.add_argument("--seed", type=int, default=0, help="порядок кропов на странице")
    p.add_argument("--allow-in-repo", action="store_true")
    e = sub.add_parser("evaluate")
    e.add_argument("--sample", default="eval/pseudo_review/sample.csv")
    e.add_argument("--reviews", nargs="+", default=["eval/pseudo_review/pseudo_review_*.csv"])
    e.add_argument("--labels", default="data/pseudo_labels/train_v2/pseudo_labels_train.csv", help="для оценки с весами классов (необязательно)")
    e.add_argument("--threshold", type=float, default=0.80)
    e.add_argument("--min-n", type=int, default=8)
    e.add_argument("--out-md")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "sample":
            res = sample(a.labels, a.out, a.index, a.seed, a.n_common, a.n_own, gold_glob=a.gold)
            print(sample_md(res, a.seed))
            print(f"записано: {a.out}")
        elif a.cmd == "prepare":
            for lab, n, nc, html_p, csv_p in prepare(a.sample, a.out_dir, a.only, a.blind, a.seed, a.allow_in_repo):
                print(f"{lab}: {n} кропов (из них общих {nc})\n  страница: {html_p}\n  CSV:      {csv_p}")
        else:
            md, _ = evaluate(a.sample, a.reviews, a.threshold, a.min_n, a.labels)
            if a.out_md:
                backup(a.out_md)
                Path(a.out_md).parent.mkdir(parents=True, exist_ok=True)
                Path(a.out_md).write_text(md, encoding="utf-8")
                print(f"записано: {a.out_md}")
            else:
                print(md)
    except InputError as ex:
        print(f"Ошибка: {ex}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
