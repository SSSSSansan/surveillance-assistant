"""Streamlit blocks for «Quality» (Report, item 7) and «Method comparison» (Report, item 8 and page Methods, T26).
All numbers come from agent/quality_helpers.py (files of the repository); nothing is shown that was not computed.
Tested on a stub of streamlit only (eval/test_quality.py): the look in a real browser is not checked."""
from __future__ import annotations

from agent import quality_helpers as qh
from agent import report_helpers as rh


def _title(st, text):
    st.markdown(f'<div class="rtitle">{text}</div>', unsafe_allow_html=True)


def gold_videos(root=qh.ROOT):
    gold, _, _, _ = qh.load_gold(root)
    return sorted({k[0] for k in gold})


def render_quality(st, root=qh.ROOT, video_id=None):
    """Item 7: figures of the method the chat uses now, quality by crop height, people count, labeler agreement."""
    _title(st, "Quality")
    st.markdown(rh.REPORT_CSS + qh.QUALITY_CSS, unsafe_allow_html=True)
    rows, info = qh.clothing_rows(root, video_id)
    counts, cinfo = qh.count_rows(root, video_id)
    if not rows and not counts:
        st.caption("No data: gold labels (eval/gold_real, eval/gold) or benchmark results (server_runs2) are not found "
                   "for this video.")
        return rows, info, counts
    chat = qh.chat_method(root)
    mine = next((r for r in rows if qh.is_chat(r, chat)), None)
    if mine:
        st.caption(f"Method that described the snapshots: {mine['method']} (inferred from vlm/snapshots_vlm.json and the default "
                   "prompt variant, not stored in the database).")
        tiles = [("Color accuracy", f"{mine['accuracy']:.1%}", f"±{mine['ci']:.1%} (95%), n={mine['n']}"),
                 ("Macro-F1", f"{mine['macro_f1']:.3f}", "mean F1 over the colors present in gold"),
                 ("Top-2", f"{mine['top2']:.1%}", "gold color equals color or color_2"),
                 ("Unknown", f"{mine['unknown']:.1%}", "share of crops answered 'unknown'")]
        if mine.get("type_accuracy") is not None:
            tiles.append(("Type accuracy", f"{mine['type_accuracy']:.1%}", ""))
        for col, (name, value, hint) in zip(st.columns(len(tiles)), tiles):
            col.metric(name, value, help=hint or None)
        bars = [(b, mine["h_" + b][0] * 100) for b, _, _ in qh.sm.BUCKETS if mine.get("h_" + b)]
        if bars:
            st.markdown(f'<div class="rpanel"><b>Color accuracy by crop height, %</b>{rh.bars_html(bars)}</div>',
                        unsafe_allow_html=True)
            st.caption("Number of crops per height group: " + ", ".join(
                f"{b} px: {mine['h_' + b][1]}" for b, _, _ in qh.sm.BUCKETS if mine.get("h_" + b)))
    else:
        st.caption("The method that described the snapshots is not among the benchmark runs, so only the full comparison below is shown.")
    st.caption(f"Gold: {info['usable']} usable crops of {info['objects']} (labelers disagree on color for "
               f"{info['conflicts']}; those are not scored; {info['excluded_fewshot']} few-shot crops are excluded). "
               "Low agreement between people is the ceiling of accuracy for any model.")
    agree = qh.agreement_rows(root)
    if agree:
        st.dataframe([{"Pair": x["pair"], "Field": x["field"], "Objects": x["n"], "Agree": f"{x['agree']:.1%}",
                       "Cohen's kappa": f"{x['kappa']:.3f}"} for x in agree], hide_index=True, width="stretch")
    if counts:
        st.markdown("**People count: VLM modes against the human count**")
        st.markdown(qh.table_html(counts, qh.COUNT_COLS), unsafe_allow_html=True)
        st.caption(f"{cinfo['frames']} labeled frames. With fewer than three labelers the 'lower median' rule biases "
                   "the human count down. The YOLO baseline is not in this table (frames_index.json is not in the repo).")
    return rows, info, counts


BRIEF = ("accuracy", "macro_f1", "type_accuracy", "sec")


def render_final(st, root=qh.ROOT):
    """Methods, first tab: results/final_table.md as bars, color and type accuracy side by side."""
    st.markdown(rh.REPORT_CSS + qh.QUALITY_CSS, unsafe_allow_html=True)
    rows = qh.final_rows(root)
    if not rows:
        st.caption("No data: results/final_table.md is not found.")
        return rows
    for col, key, name in zip(st.columns(2), ("color", "type"), ("Clothing color", "Clothing type")):
        col.markdown(f'<div class="rpanel"><div class="rtitle">{name}, accuracy</div>{qh.final_bars_html(rows, key)}</div>',
                     unsafe_allow_html=True)
    st.caption(f"MEVA test, 2 videos, {rows[0]['n_color']} people with a gold color and {rows[0]['n_type']} with a gold type. "
               "The thin line is the 95% interval: differences of a few points are not proven. "
               "Quick and Deep mark the methods behind the switch in the chat. Cascade: the 20% least certain people go to "
               "the vision-language model. Source: results/final_table.md.")
    return rows


def render_benchmark(st, root=qh.ROOT, video_id=None):
    """Methods, second tab: the earlier comparison of prompts and models. Short by default, everything by a toggle."""
    st.markdown(rh.REPORT_CSS + qh.QUALITY_CSS, unsafe_allow_html=True)
    rows, _ = qh.clothing_rows(root, video_id)
    if not rows:
        st.caption("No data: no method results match the gold labels yet.")
        return rows
    full = st.toggle(f"All {len(rows)} runs and all metrics", key="bench_full")
    cols = qh.CLOTHING_COLS if full else [c for c in qh.CLOTHING_COLS if c[0] in BRIEF]
    st.markdown(f'<div class="rpanel" style="overflow-x:auto">{qh.table_html(rows if full else rows[:8], cols)}</div>',
                unsafe_allow_html=True)
    st.caption(qh.NO_WINNER_NOTE)
    return rows


def render_comparison(st, root=qh.ROOT, video_id=None, title=True):
    """Item 8 / page T26: method x metric, best value of each column highlighted, the chat's method marked."""
    if title:
        _title(st, "Method comparison")
    st.markdown(rh.REPORT_CSS + qh.QUALITY_CSS, unsafe_allow_html=True)
    rows, info = qh.clothing_rows(root, video_id)
    if not rows:
        st.caption("No data: no method results match the gold labels yet.")
        return rows
    chat = qh.chat_method(root)
    st.markdown(qh.table_html(rows, qh.CLOTHING_COLS, chat, lambda r: qh.is_chat(r, chat)), unsafe_allow_html=True)
    st.caption(qh.NO_WINNER_NOTE)
    st.caption("Method name = model_mode_variant (R1 = one crop per request). hist and siglip are the CV baselines; "
               "they give no clothing type, so the type column is empty.")
    return rows


def _head_metric(met, head, key):
    """Число из metrics[head][key] округлённое до 3 знаков; нет значения -> пусто (ничего не выдумываем)."""
    v = (met.get(head) or {}).get(key) if isinstance(met.get(head), dict) else None
    return round(v, 3) if isinstance(v, (int, float)) and not isinstance(v, bool) else ""


def models_table(models):
    """Rows for the «Trained models» table: accuracy and macro-F1 per head in separate columns (empty if not reported),
    plus the full metrics as compact text. A missing value stays empty."""
    import json
    rows = []
    for m in models:
        met = m.get("metrics") or {}
        row = {"Model": m.get("model_id", ""), "Kind": m.get("kind", ""), "Heads": m.get("heads") or "",
               "Train clips": len(m.get("train_clips") or []),
               "Train crops": m.get("n_train") if m.get("n_train") is not None else "",
               "Trained at": m.get("trained_at") or ""}
        for head in ("color", "type", "gender"):
            row[f"{head.capitalize()} acc"] = _head_metric(met, head, "accuracy")
            row[f"{head.capitalize()} F1"] = _head_metric(met, head, "macro_f1")
        ns = [(met.get(h) or {}).get("n") for h in ("color", "type", "gender") if isinstance(met.get(h), dict)]
        ns = [n for n in ns if isinstance(n, (int, float)) and not isinstance(n, bool)]
        row["Test n"] = int(max(ns)) if ns else ""
        row["Metrics"] = json.dumps(met, ensure_ascii=False, sort_keys=True) if met else ""
        row["Split note"] = m.get("split_note") or ""
        rows.append(row)
    return rows


def render_models(st, models):
    """Page Methods (T60): which trained models exist, on which clips they were trained, and their metrics (table `models`)."""
    _title(st, "Trained models")
    if not models:
        st.caption("No trained models are registered yet (table `models` is empty or the database is not connected). "
                   "Register one with: py -m database.stage4_loader models add models.json")
        return []
    rows = models_table(models)
    st.dataframe(rows, hide_index=True, width="stretch",
                 column_order=["Model", "Color acc", "Color F1", "Type acc", "Type F1", "Gender acc", "Test n", "Trained at"])
    st.caption("Train clips are checked against the gold videos when a model is registered: a model trained on a "
               "gold video is rejected as a leak. The other columns can be switched on in the table menu. Metrics are as reported by the person who registered the model.")
    return rows