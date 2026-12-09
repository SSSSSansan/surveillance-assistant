"""T65. Слепая быстрая разметка кропов КБТУ (цвет, второй цвет, тип, visible, гендер): локальная страница, только клавиатура.

    python -m eval.kbtu_label --index kbtu_local/kbtu_crops_index.json --root kbtu_local \
        --out kbtu_local/gold_people_kbtu_saniya.csv --labeler Saniya

Запускает маленький сервер на 127.0.0.1 (только этот компьютер, случайный токен в адресе) и печатает адрес страницы.
HTML-файл на диск не пишется, кропы отдаются сервером из --root и никуда не уходят. После каждого кропа (Enter) CSV
сохраняется целиком: закрыл страницу, запустил снова с тем же --out и продолжаешь с первого неразмеченного кропа.

СЛЕПОЙ РЕЖИМ: на странице нет подсказок VLM и классификатора, поля пустые. Кропы только с kept = true, порядок как в индексе,
box_h берётся из индекса. Кропы показываются как есть (не уменьшаются файлом и не размываются).

Клавиши (по физическим клавишам, раскладка не важна):
  цвет        R red  O orange  Y yellow  G green  B blue  U purple  I pink  N brown  K black  W white  A gray  E beige  M multicolor  Q unknown
  2-й цвет    Shift + клавиша цвета (ещё раз Shift + та же клавиша снимает)
  тип         1 sweater  2 hoodie  3 t-shirt  4 shirt  5 jacket  6 coat  7 dress  8 pants_only  9 vest  0 uniform  - other  = unknown
  visible     Z да  X спиной  C частично  V не видно
  гендер      , male  . female  / unknown
  Enter       сохранить и дальше (нужны цвет, тип, visible, гендер)     Backspace  назад     Esc  очистить кроп

Выход: CSV как eval/gold_real/gold_people_saniya.csv (video_id, snapshot_id, person_idx, color, color_2, type, visible, box_h, labeler)
плюс gender и dataset = kbtu. Файл должен лежать вне репозитория или в папке, закрытой .gitignore (kbtu_*/ или data/);
иначе скрипт отказывается (--allow-in-repo снимает проверку). Гендер = воспринимаемый внешний признак (раздел 16 плана).
Если пути кропов в индексе абсолютные или другого вида, кроп ищется по имени файла внутри --root; сколько не нашлось, печатается.
--check только проверяет индекс и кропы и выходит.
"""
import argparse
import csv
import json
import os
import secrets
import subprocess
import sys
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from vlm.describers.base import COLORS, TYPES  # noqa: E402

VISIBLE = ("да", "спиной", "частично", "не видно")
GENDERS = ("male", "female", "unknown")
OUT_COLS = ["video_id", "snapshot_id", "person_idx", "color", "color_2", "type", "visible", "box_h", "labeler", "gender", "dataset"]
DATASET = "kbtu"
COLOR_KEYS = ("KeyR", "KeyO", "KeyY", "KeyG", "KeyB", "KeyU", "KeyI", "KeyN", "KeyK", "KeyW", "KeyA", "KeyE", "KeyM", "KeyQ")
TYPE_KEYS = ("Digit1", "Digit2", "Digit3", "Digit4", "Digit5", "Digit6", "Digit7", "Digit8", "Digit9", "Digit0", "Minus", "Equal")
VISIBLE_KEYS = ("KeyZ", "KeyX", "KeyC", "KeyV")
GENDER_KEYS = ("Comma", "Period", "Slash")
KEY_LABEL = {"Minus": "-", "Equal": "=", "Comma": ",", "Period": ".", "Slash": "/"}
assert len(COLOR_KEYS) == len(COLORS) and len(TYPE_KEYS) == len(TYPES), "словарь vlm/describers/base.py изменился: обнови клавиши"
IMG_EXT = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp", ".bmp": "image/bmp"}


class InputError(Exception):
    pass


def key_of(r) -> tuple:
    return (str(r["video_id"]), str(r["snapshot_id"]).strip(), int(r["person_idx"]))


# ---------- индекс и поиск кропов ----------

def _is_kept(e) -> bool:
    k = e.get("kept")
    return k is True or (isinstance(k, str) and k.strip().lower() == "true") or k == 1 and not isinstance(k, bool)


def load_index(path) -> list:
    """Индекс кропов (список или объект со списком) -> только kept = true, порядок как в индексе, без повторов ключа."""
    p = Path(path)
    if not p.is_file():
        raise InputError(f"нет индекса кропов: {p}")
    data = json.loads(p.read_text(encoding="utf-8-sig"))
    if isinstance(data, dict):
        lst = data.get("crops") or data.get("items") or next((v for v in data.values() if isinstance(v, list)), None)
    else:
        lst = data
    if not isinstance(lst, list):
        raise InputError(f"{p}: ожидался список кропов или объект со списком crops")
    out, seen = [], set()
    for e in lst:
        if not isinstance(e, dict) or not _is_kept(e):
            continue
        for k in ("video_id", "snapshot_id", "person_idx"):
            if e.get(k) in (None, ""):
                raise InputError(f"{p}: у кропа нет поля {k}: {str(e)[:120]}")
        k = key_of(e)
        if k in seen:
            continue  # повтор ключа: берём первый
        seen.add(k)
        out.append(e)
    return out


class CropFinder:
    """Путь кропа из индекса -> файл на диске. Порядок: как записано (от корня копии и от --root), иначе по имени файла внутри --root."""

    def __init__(self, root, repo_root=ROOT):
        self.root = Path(root)
        self.repo = Path(repo_root)
        self._by_name = None
        self.by_name_hits = 0

    def _names(self) -> dict:
        if self._by_name is None:
            self._by_name = {}
            if self.root.is_dir():
                for dp, _, fns in os.walk(self.root):
                    for fn in fns:
                        if Path(fn).suffix.lower() in IMG_EXT:
                            self._by_name.setdefault(fn, []).append(Path(dp) / fn)
        return self._by_name

    def find(self, entry):
        raw = [entry.get("full_path"), entry.get("path")]
        raw = [r for r in raw if r]
        for r in raw:
            p = Path(r)
            for c in ([p] if p.is_absolute() else [self.repo / p, self.root / p]):
                if c.is_file() and c.suffix.lower() in IMG_EXT:
                    return c
        for r in raw:
            hits = self._names().get(Path(str(r).replace("\\", "/")).name)
            if hits:
                self.by_name_hits += 1
                vid = str(entry.get("video_id", ""))
                want_full = r == entry.get("full_path")
                hits = sorted(hits, key=lambda h: (-(vid in str(h)), -(want_full and "full" in h.parts), str(h)))
                return hits[0]
        return None


# ---------- разметка ----------

def validate_label(lab: dict) -> dict:
    """-> очищенный dict color, color_2, type, visible, gender; бросает InputError. color_2 необязателен."""
    out = {k: (lab.get(k) or "").strip() for k in ("color", "color_2", "type", "visible", "gender")}
    for k, allowed in (("color", COLORS), ("type", TYPES), ("visible", VISIBLE), ("gender", GENDERS)):
        if not out[k]:
            raise InputError(f"{k}: поле обязательно")
        if out[k] not in allowed:
            raise InputError(f"{k}: {out[k]!r} не из словаря")
    if out["color_2"]:
        if out["color_2"] not in COLORS:
            raise InputError(f"color_2: {out['color_2']!r} не из словаря")
        if out["color_2"] == out["color"]:
            raise InputError("color_2 совпадает с color")
    return out


def _box_h(e):
    try:
        return round(float(e.get("box_h")), 1)
    except (TypeError, ValueError):
        return ""


def check_out_path(path: Path, allow_in_repo: bool = False, repo_root=ROOT) -> None:
    """Файлы с кропами людей и разметкой не должны попасть в git: вне репо, либо путь закрыт .gitignore."""
    path = Path(path).resolve()
    try:
        path.relative_to(Path(repo_root).resolve())
    except ValueError:
        return
    if allow_in_repo:
        return
    try:
        res = subprocess.run(["git", "check-ignore", "-q", str(path)], cwd=str(repo_root), capture_output=True)
        ignored = res.returncode == 0
    except OSError:
        ignored = False
    if not ignored:
        raise InputError(f"{path} внутри репозитория и не закрыт .gitignore: положи файл вне репо или в kbtu_*/ или data/ "
                         "(или --allow-in-repo)")


class Session:
    def __init__(self, index, root, out, labeler="Saniya", repo_root=ROOT):
        self.items = load_index(index)
        if not self.items:
            raise InputError(f"в {index} нет кропов с kept = true")
        self.out = Path(out)
        self.labeler = labeler
        self.lock = threading.Lock()
        finder = CropFinder(root, repo_root)
        self.paths = [finder.find(e) for e in self.items]
        self.by_name_hits = finder.by_name_hits
        self.missing = sum(1 for p in self.paths if p is None)
        self.keys = [key_of(e) for e in self.items]
        self.labels = {}
        self.extra = []  # строки из файла, которых нет в индексе: не теряем
        self._load_existing()

    def _load_existing(self):
        if not self.out.is_file():
            return
        known = set(self.keys)
        with open(self.out, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                try:
                    k = key_of(r)
                except (KeyError, ValueError, TypeError):
                    continue
                if k in known:
                    self.labels[k] = {c: (r.get(c) or "") for c in ("color", "color_2", "type", "visible", "gender")}
                else:
                    self.extra.append({c: r.get(c, "") for c in OUT_COLS})

    def first_unlabeled(self) -> int:
        for i, k in enumerate(self.keys):
            if k not in self.labels:
                return i
        return len(self.items)

    def state(self) -> dict:
        items = []
        for i, e in enumerate(self.items):
            k = self.keys[i]
            items.append({"i": i, "found": self.paths[i] is not None, "box_h": _box_h(e), "label": self.labels.get(k)})
        return {"n": len(items), "start": self.first_unlabeled(), "items": items,
                "vocab": {"color": list(COLORS), "type": list(TYPES), "visible": list(VISIBLE), "gender": list(GENDERS)},
                "keys": {"color": dict(zip(COLOR_KEYS, COLORS)), "type": dict(zip(TYPE_KEYS, TYPES)),
                         "visible": dict(zip(VISIBLE_KEYS, VISIBLE)), "gender": dict(zip(GENDER_KEYS, GENDERS))},
                "key_label": {k: KEY_LABEL.get(k, k[-1]) for k in COLOR_KEYS + TYPE_KEYS + VISIBLE_KEYS + GENDER_KEYS}}

    def save(self, i: int, label: dict) -> int:
        if not isinstance(i, int) or not 0 <= i < len(self.items):
            raise InputError("нет такого кропа")
        if self.paths[i] is None:
            raise InputError("кроп не найден на диске: не размечаем")
        clean = validate_label(label)
        with self.lock:
            self.labels[self.keys[i]] = clean
            self.write()
            return len(self.labels)

    def write(self):
        rows = []
        for e, k in zip(self.items, self.keys):
            lab = self.labels.get(k)
            if lab:
                rows.append({"video_id": k[0], "snapshot_id": k[1], "person_idx": k[2], "color": lab["color"], "color_2": lab["color_2"],
                             "type": lab["type"], "visible": lab["visible"], "box_h": _box_h(e), "labeler": self.labeler,
                             "gender": lab["gender"], "dataset": DATASET})
        rows += self.extra
        self.out.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".kbtu_label_", suffix=".csv", dir=str(self.out.parent))
        try:
            with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=OUT_COLS)
                w.writeheader()
                w.writerows(rows)
            os.replace(tmp, self.out)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)


# ---------- сервер и страница ----------

PAGE = """<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>T65 разметка КБТУ</title><style>
body{margin:0;font:16px system-ui,sans-serif;background:#161616;color:#eee;display:flex;height:100vh}
#left{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;min-width:0}
#img{height:76vh;max-width:100%;object-fit:contain;background:#000}
#top{padding:8px;font-size:20px}#msg{height:24px;color:#f88}
#right{width:430px;padding:12px;overflow:auto;background:#1f1f1f;font-size:14px}
.row{margin:8px 0}.row b{display:block;color:#9ab;margin-bottom:3px}
.chip{display:inline-block;margin:2px;padding:3px 7px;border:1px solid #555;border-radius:5px}
.chip i{color:#fc6;font-style:normal;margin-right:4px}.chip.on{background:#2a6;border-color:#2a6;color:#fff}.chip.on2{background:#36c;border-color:#36c}
.bad{outline:2px solid #e44;border-radius:6px}small{color:#999}
</style></head><body><div id="left"><div id="top"></div><img id="img" alt=""><div id="msg"></div></div>
<div id="right"><div id="cols"></div><p><small>Enter сохранить и дальше · Backspace назад · Esc очистить · Shift+цвет = второй цвет.
Без подсказок моделей. Страница работает только на этом компьютере.</small></p></div>
<script>
var T=new URLSearchParams(location.search).get('t'),S=null,cur=0,lab={},busy=false;
function api(path,opt){return fetch(path+(path.indexOf('?')<0?'?':'&')+'t='+T,opt).then(function(r){return r.json().then(function(j){j._ok=r.ok;return j;});});}
function chips(field){var h='';var keys=S.keys[field];for(var code in keys){var v=keys[code];var on=lab[field]===v?' on':'';
 if(field==='color'&&lab.color_2===v)on=' on2';h+='<span class="chip'+on+'"><i>'+S.key_label[code]+'</i>'+v+'</span>';}return h;}
function render(){var d=document.getElementById('cols');
 d.innerHTML='<div class="row" id="r_color"><b>цвет (Shift = второй)</b>'+chips('color')+'</div><div class="row" id="r_type"><b>тип</b>'+chips('type')+
 '</div><div class="row" id="r_visible"><b>visible</b>'+chips('visible')+'</div><div class="row" id="r_gender"><b>гендер</b>'+chips('gender')+'</div>';
 var it=S.items[cur],done=0;S.items.forEach(function(x){if(x.label)done++;});
 document.getElementById('top').textContent=(cur+1)+' из '+S.n+'   (размечено '+done+')   box_h '+it.box_h;
 var im=document.getElementById('img');im.style.visibility=it.found?'visible':'hidden';
 if(it.found)im.src='/crop/'+cur+'?t='+T;
 document.getElementById('msg').textContent=it.found?'':'кроп не найден на диске: Enter пропустит';}
function load(i){cur=i;var l=S.items[i].label;lab=l?JSON.parse(JSON.stringify(l)):{};render();}
function setf(f,v){lab[f]=v;render();}
function next(){if(cur<S.n-1){load(cur+1);}else{document.getElementById('msg').style.color='#6e6';document.getElementById('msg').textContent='последний кроп сохранён: разметка закончена';}}
function enter(){if(busy)return;var it=S.items[cur];if(!it.found){next();return;}
 var miss=['color','type','visible','gender'].filter(function(f){return !lab[f];});
 if(miss.length){document.getElementById('msg').style.color='#f88';document.getElementById('msg').textContent='не заполнено: '+miss.join(', ');
  miss.forEach(function(f){document.getElementById('r_'+f).className+=' bad';});return;}
 busy=true;api('/api/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({i:cur,label:lab})}).then(function(j){busy=false;
  if(!j._ok){document.getElementById('msg').textContent=j.error||'ошибка сохранения';return;}
  document.getElementById('msg').style.color='#f88';S.items[cur].label={color:lab.color,color_2:lab.color_2||'',type:lab.type,visible:lab.visible,gender:lab.gender};next();});}
document.addEventListener('keydown',function(e){if(!S||e.ctrlKey||e.metaKey||e.altKey)return;var c=e.code;
 if(c==='Enter'){e.preventDefault();enter();return;}
 if(c==='Backspace'){e.preventDefault();if(cur>0)load(cur-1);return;}
 if(c==='Escape'){e.preventDefault();lab={};render();return;}
 if(S.keys.color[c]){e.preventDefault();var v=S.keys.color[c];if(e.shiftKey){lab.color_2=(lab.color_2===v)?'':v;render();}else{lab.color=v;if(lab.color_2===v)lab.color_2='';render();}return;}
 if(e.shiftKey)return;
 var f=S.keys.type[c]?'type':S.keys.visible[c]?'visible':S.keys.gender[c]?'gender':null;
 if(f){e.preventDefault();setf(f,S.keys[f][c]);}});
api('/api/state').then(function(j){S=j;load(S.start<S.n?S.start:S.n-1);});
</script></body></html>"""


def make_handler(session: Session, token: str, port_holder: list):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _host_ok(self) -> bool:
            host = (self.headers.get("Host") or "").split(":")[0]
            return host in ("127.0.0.1", "localhost")

        def _send(self, code, body: bytes, ctype="application/json; charset=utf-8"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

        def _auth(self, q) -> bool:
            if not self._host_ok() or (q.get("t") or [""])[0] != token:
                self._json(403, {"error": "нет доступа"})
                return False
            return True

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if not self._auth(q):
                return
            if u.path == "/":
                return self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            if u.path == "/api/state":
                return self._json(200, session.state())
            if u.path.startswith("/crop/"):
                try:
                    p = session.paths[int(u.path.split("/")[2])]
                except (ValueError, IndexError):
                    p = None
                if p is None:
                    return self._json(404, {"error": "нет кропа"})
                return self._send(200, Path(p).read_bytes(), IMG_EXT.get(Path(p).suffix.lower(), "application/octet-stream"))
            self._json(404, {"error": "нет такой страницы"})

        def do_POST(self):
            u = urlparse(self.path)
            if not self._auth(parse_qs(u.query)):
                return
            if u.path != "/api/save":
                return self._json(404, {"error": "нет такой страницы"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                done = session.save(body.get("i"), body.get("label") or {})
            except (ValueError, InputError) as e:
                return self._json(400, {"error": str(e)})
            self._json(200, {"ok": True, "labeled": done})

    return H


def make_server(session: Session, port: int = 8765):
    token = secrets.token_urlsafe(9)
    holder = []
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(session, token, holder))
    return srv, token


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="kbtu_local/kbtu_crops_index.json")
    ap.add_argument("--root", default="kbtu_local", help="папка с кропами; сюда же ищем по имени файла, если пути в индексе другого вида")
    ap.add_argument("--out", default="kbtu_local/gold_people_kbtu_saniya.csv")
    ap.add_argument("--labeler", default="Saniya")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--check", action="store_true", help="только проверить индекс и кропы")
    ap.add_argument("--allow-in-repo", action="store_true")
    a = ap.parse_args(argv)
    try:
        check_out_path(Path(a.out), a.allow_in_repo)
        s = Session(a.index, a.root, a.out, a.labeler)
    except InputError as e:
        print("ОШИБКА:", e)
        return 2
    print(f"кропов kept = true: {len(s.items)}; не найдено на диске: {s.missing}; найдено по имени файла (пути в индексе не подошли): {s.by_name_hits}")
    print(f"уже размечено в {a.out}: {len(s.labels)}; продолжаем с кропа {s.first_unlabeled() + 1}")
    if a.check:
        return 0 if not s.missing else 1
    srv, token = make_server(s, a.port)
    url = f"http://127.0.0.1:{srv.server_address[1]}/?t={token}"
    print("страница (только на этом компьютере):", url)
    print("CSV:", Path(a.out).resolve(), "| остановить: Ctrl+C")
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
