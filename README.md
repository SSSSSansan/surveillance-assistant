# Vision-based AI Assistant for Surveillance

A diploma project: a chat assistant that answers questions about surveillance video, such as
"Was there a person in a red sweater?" or "How many people were there at 90 seconds?".

## 1. Idea

The video is turned into a small, searchable archive, and the assistant answers questions from that archive:

1. **Video**: school camera recordings from the MEVA dataset (camera G421).
2. **People detection**: a detector counts people and gives their boxes. In stage 1 a tracker and zones also
   produce events (enter, approach a zone, and so on) with short clips.
3. **Snapshots**: one frame every 30 seconds, with the people count and boxes for each frame.
4. **VLM description**: every person crop goes to a vision-language model, which returns the clothing color, the
   clothing type and a short description from a closed vocabulary.
5. **Database**: events, snapshots and people go to PostgreSQL. The demo mode uses SQLite with test data.
6. **Agent**: a local LLM with tool calling picks a function (`search_by_clothing`, `count_people_at`,
   `query_events`, ...) and answers in the chat with times and frames.
7. **Web UI** (Streamlit): chat, an archive page, a report page and a labeling page.

## 2. Pipeline

```mermaid
flowchart LR
    V[MEVA video] --> D[Detector + tracker<br/>cv/]
    D --> E[Events + clips<br/>stage 1]
    D --> S[Snapshots every 30 s<br/>people count + boxes]
    S --> C[Person crops<br/>cv/crop_people.py]
    C --> M[VLM: color, type, description<br/>vlm/]
    E --> DB[(PostgreSQL / demo SQLite<br/>database/)]
    M --> DB
    S --> DB
    DB --> A[Agent with tool calling<br/>agent/runner.py]
    A --> UI[Streamlit: chat, Timeline, Archive, Report, Methods<br/>agent/app.py, agent/pages/]
    C --> B[Benchmark vs gold labels<br/>eval/]
    M --> B
```

## 3. Team

- **Saniya**: team lead; VLM part (model serving on the GPU server, prompts, clothing description), the
  stage 3 VLM benchmark, the stage 6 evaluation protocol and the final numbers.
- **Aray**: computer vision. MEVA data, detection and tracking, events, snapshots, person crops and the
  non-VLM clothing methods.
- **Aigerim**: database, agent and front end. Schemas and loaders, agent tools, the Streamlit pages and the
  comparison of local LLMs for the agent.
- **Scientific advisor**: Aidyn Abirov. 

## 4. Repository layout

| Folder | What is inside |
|---|---|
| `agent/` | Streamlit app (`app.py`), pages (`pages/`: Archive, Report, Methods, Timeline; Labeling is not in the menu, open `/Labeling`), logo (`brand.py`), agent loop (`runner.py`), LLM client (`llm.py`), tools (`tools.py`, `snapshot_tools.py`, `tool_schemas.py`), demo SQLite database (`demo_db.py`) |
| `database/` | SQL schemas (`schema.sql`, `schema_snapshots.sql`, `schema_gold.sql`), loaders (`loader.py`, `snapshots_loader.py`, `gold_loader.py`), seed and demo data |
| `cv/` | MEVA download, tracking, zones, events, snapshots (`sample_snapshots.py`), person crops (`crop_people.py`), color histogram method (`color_hist.py`), track voting (`track_vote.py`) |
| `vlm/` | VLM prompts (`prompts.py`), describers (`describers/`: VLM API, SigLIP, PAR), server-side runner (`run_predictions.py`), vLLM server scripts (`server/`) |
| `eval/` | Tests, benchmarks and scoring (`score_methods.py`, `bench_clothing.py`, `bench_count.py`, `summarize_runs.py`, `summarize_counts.py`, `plot_height_accuracy.py`), agent evaluation (`eval_agent.py`, `compare_models.py`, `questions.csv`) |
| `eval/gold/`, `eval/gold_real/` | Gold labels from the labelers (see section 7) |
| `ml/` | Clothing classifiers (ResNet18 and SigLIP): data loading (`data.py`), networks (`nets.py`), training (`train.py`), inference (`predict.py`), metrics |
| `models/` | One folder per trained classifier: `record.json` (recipe, data split, metrics), `metrics.json`, `config.json`. The weights `model.pt` are ignored by git |
| `kbtu_local/` | **Local only, not in git (`kbtu_*/` in `.gitignore`).** The second domain (KBTU recordings), its labels, predictions and local VLM runs. Not published |
| `results/` | Outputs of the CV clothing methods and classifiers; `final_table.md` is the stage 6 final table (script `eval/final_table.py`) |
| `server_runs2/` | Stage 3 VLM runs on the GPU server: predictions, run log, summaries, plot |
| `docs/` | Plans, stack document, stage reports, runbooks (mostly in Russian) |
| `configs/` | `agent.example.env`: example environment for the agent |
| `demo_frames/` | Frames of the demo video used by the demo database |

## 5. Quick start

All commands run from the repository root.

### Install from scratch

Python 3.12 (checked with 3.12.1 on Windows). The app (agent, database loaders, Streamlit UI, tests) needs only
`requirements.txt`; the heavier sets are separate:

| File | For |
|---|---|
| `requirements.txt` | agent, loaders, UI, `eval.run_tests` (pinned versions) |
| `requirements-search.txt` | optional: BGE-M3 embeddings for `search_descriptions` and `database.loader embed` (pulls torch) |
| `cv/requirements.txt` | YOLO11s, ByteTrack, zones, events and clips |
| `ml/requirements.txt` | training and running the clothing classifiers |

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt      # Windows: .venv\Scripts\python -m pip ...
.venv/bin/python -m eval.run_tests                       # all checks, no database or LLM needed
```

Settings are environment variables; `.env.example` lists the ones the demo uses (database, LLM, clothing source,
classifier threshold). Copy the values into your terminal; a real `.env` with a password is ignored by git.

What is **not** in the repository, so a run from scratch uses only the parts below:

- **Data.** MEVA videos and frames are downloaded separately (section 7). KBTU recordings, frames, crops and
  predictions are kept only locally (`kbtu_*/` in `.gitignore`) and are not published.
- **Classifier weights.** `models/**/model.pt` is ignored by git. `models/*/record.json` (metrics, recipe, data
  split) is in the repository. The weights are not published yet and are available from the team on request.
  Without them the agent still answers from predictions already loaded into the database.
- **Licence.** No licence file yet: the rights of the team and the university and the licences of the
  dependencies, model weights and datasets (MEVA is research-only) are still being checked. Until then the
  project is not called fully open source.

### Demo mode (no database)

```bash
.venv/bin/python -m streamlit run agent/app.py
```

Press **Go to chat**, open **Settings** in the sidebar and choose **Demo data**. The demo database is built in
memory from `database/schema.sql`, `database/seed.sql` and `database/seed_snapshots.json`. If PostgreSQL is
selected and `DATABASE_URL` is not set, the agent tools fail.

### LLM through Ollama

The agent uses any OpenAI-compatible endpoint. The default (`agent/config.py`) is Ollama on `localhost`:

```bash
export LLM_BASE_URL=http://localhost:11434/v1
export LLM_MODEL=qwen2.5:7b
export LLM_API_KEY=EMPTY
```

The agent's system prompt is long; with Ollama's default context the tool calls can break. A 32k-context
variant of the same model is used for the demo:

```bash
printf 'FROM qwen2.5:7b\nPARAMETER num_ctx 32768\n' > Modelfile
ollama create qwen2.5-7b-32k -f Modelfile
export LLM_MODEL=qwen2.5-7b-32k
```

The endpoint and model can also be changed in **Settings** in the sidebar. Optional variables are
`LLM_MAX_TOKENS`, `LLM_TIMEOUT`, `DEFAULT_VIDEO_ID`, `CLIPS_ROOT` and `UI_THEME`. All of them are listed in
`configs/agent.example.env`.

### PostgreSQL mode

```bash
export DATABASE_URL=postgresql://<user>:<password>@localhost:5432/<db>
python -m database.snapshots_loader --init-schema && python -m database.snapshots_loader database/seed_snapshots.json
```

`database/seed_snapshots.json` is synthetic demo data. For a real video pass the snapshots file produced by the
CV and VLM steps instead (same format; it is not stored in the repository).

The full loading steps for events, VLM descriptions, embeddings and gold tables are in
`docs/database_and_agent_tools.md`, `docs/stage2_snapshots.md` and `database/gold_loader.py`.

All schemas (events, snapshots, gold and stage 4) are applied with one command and verified on PostgreSQL 16
(05.12.2026, clean database, psycopg2):

```bash
py -m database.init_db            # create everything, safe to repeat
py -m database.init_db --check    # only check that tables, columns and the view are in place
py -m database.init_db --smoke    # two domains x two methods per person, then rollback
py -m database.gold_loader import-people eval/gold_real/gold_people_<name>.csv
```

Also verified on PostgreSQL 16 (05.12.2026): loading events, VLM results and snapshots from `database/seed_*.json`
(`loader.py`, `snapshots_loader.py`), the agent tools `count_events` and `list_zones_cameras`, and the Streamlit
app in PostgreSQL mode (pages open without errors).

Verified on PostgreSQL 16 on real MEVA data (14.12.2026, clean database `surveillance_demo`): `init_db`, loading
`cv/events.json`, `vlm/events_with_vlm.json`, `vlm/snapshots_vlm.json`, embeddings, `models/*/record.json`, the
three gold people CSV files and classifier predictions (`stage4_loader predictions add`, MEVA and KBTU).

Verified end to end with an LLM (16.12.2026, `qwen2.5-7b-32k` in Ollama, database `surveillance_demo` with MEVA and
KBTU data, `py -m streamlit run agent/app.py`): `search_by_clothing` (classifier and VLM modes), `count_people_at`,
`count_events` and `query_events`, out-of-scope questions. Questions, expected answers from gold, actual answers,
tool calls and three repeats of key questions: `eval/t47_questions.csv`. Re-import does not create duplicates
(row counts checked before and after loading again). Known limits seen in this run: people counts come from detector
boxes and miss people in the background; CV adds extra enter/exit events; the classifier often answers
"not sure" because of `CLS_MIN_CONF=0.5`.

Verified on PostgreSQL 16.4 (29.12.2026, `py -m eval.check_tools_pg --semantic`, read only, MEVA and KBTU videos):
`get_track_timeline`, `get_event_details`, `search_descriptions` (keyword and semantic search with BGE-M3; search was
checked on MEVA only, because the KBTU events have no VLM descriptions).

Clothing answers in the chat have two modes: Quick (SigLIP, `CLS_METHOD`) and Deep (Qwen3.5-9B, `DEEP_METHOD`). Both read
predictions already stored in `person_predictions`; neither runs a model, and Deep is not the 20 % cascade.

### Tests

```bash
.venv/bin/python -m eval.run_tests
```
```bash
.venv/bin/python -m pytest eval/test_stage3_vlm.py -q
```
```bash
python3 -m eval.test_cv_methods
```

- `eval.run_tests` covers the database, agent tools, agent, snapshots, gold, labeling, design and report. It
  first runs `eval.build`, which regenerates `eval/questions.csv` and the seed files.
- `test_stage3_vlm.py` covers the VLM benchmark code against a fake VLM server.
- `test_cv_methods` needs OpenCV and scikit-learn.

## 6. Stages

- **Stage 1: events.** MEVA download and ground truth, YOLO11s + ByteTrack, zones, events and clips (`cv/`).
  Clip descriptions were made with Qwen3-VL 4B on vLLM (prompts A and B). The stage also built the database
  schema and loader, six agent tools, 30 evaluation questions, and the Streamlit page with tool calling. See
  `docs/stack-document.md`, `docs/events_format.md`, `docs/database_and_agent_tools.md` and
  `docs/t11_agent_and_ui.md`.
- **Stage 2: snapshots.** A frame every 30 s from a 5-minute video (11 snapshots).
  - YOLO11s found 11 to 18 people per frame, 159 in total.
  - Qwen3-VL 4B described the clothing of every person: color, type and description.
  - The snapshots went to the `snapshots` and `snapshot_people` tables, with the agent tools
    `search_by_clothing`, `count_people_at` and `get_snapshot_summary` and the "Archive" page.
  - See `docs/stage2_results.md` and `docs/stage2_snapshots.md`.
- **Stage 3: VLM benchmark.** Four 4-bit VLMs were served with vLLM on a shared A10 GPU: Qwen3-VL 4B, Qwen3-VL 8B,
  Qwen3.5 4B and Gemma 3 4B.
  - Clothing per crop (mode R1, prompts A, B, C few-shot and D) and people counting per frame (modes R2–R4) were
    run on 303 person crops and 22 frames from two videos.
  - Results were scored against gold labels.
  - The stage also covers the CV clothing methods (color histogram, SigLIP), the labeling page, the report page
    and a benchmark of local LLMs for the agent.
  - See `docs/stage3_vlm_results.md` and `docs/stage3_runbook.md`.

- **Stage 4: second domain and classifiers (mostly done, with caveats).** A second domain (KBTU) was added next to MEVA. Clothing classifiers
  (ResNet18 and SigLIP fine-tuned, separate heads and one multi-head model) were trained on MEVA with
  pseudo-labels (two VLMs agree) and checked against the manual gold labels of the two MEVA test videos. A cascade
  "easy cases to the classifier, hard cases to the VLM" was built (`eval/cascade.py`), and person crops, a
  train/val/test split and the leakage check were added (`cv/check_split.py`, `docs/stage4/`). See `docs/STAGE4_PLAN.md`,
  `docs/stage4_week1.md` and `results/stage4_models.md`. Open points in those documents: the KBTU comparison is
  preliminary (provisional gold), and the cascade for the improved ResNet18 was not recomputed on the wider threshold grid.
  <!-- TODO(check): confirm with Aray and Aigerim that no stage 4 task is still open; see kbtu_local/stage4_audit.md (local, not in git) -->
- **Stage 5: demo integration (partly done).** PostgreSQL loading of events, descriptions and classifier predictions for
  MEVA and KBTU, pick-up / put-down event candidates with local VLM confirmation (Qwen3.5 9B in Ollama), strict
  anonymization of KBTU frames, and the agent and UI on PostgreSQL. See `docs/stage5_results.md`,
  `docs/demo_restore.md` and `docs/aray_stage5_cv_results.md`. Known open points: the VLM confirmation of events does
  not tell pick-up from put-down, the event gold for KBTU is not approved by the team, and window scanning by zones was
  not finished when `docs/stage5_results.md` was written (it is a draft; its integration rows were updated on 27 December).
- **Stage 6: final protocol and numbers.** Honest train / val / test split on MEVA and one fixed rule for the
  cascade (section 8). See `docs/final_protocol.md` and `results/final_table.md`.

Stages 1–3 are done; stages 4 and 5 are done with the caveats above; stage 6 (final experiments, README, demo script)
is in progress. Nothing new is integrated before the demo.
<!-- TODO(check): "nothing new is integrated" is the advisor's instruction as passed on by the team lead; confirm the wording -->

## 7. Data

- The MEVA dataset is **not included** in the repository. Videos, frames, crops, clips and archives are listed
  in `.gitignore` (`data/`, `arai_data/`, `frames/`, `crops/`, `clips/`, `*.mp4`, `*.zip`). How to get the data:
  `cv/meva_fetch.py` (there is no detailed how-to in the repository).
- Gold labels from the labelers are in the repository:
  - `eval/gold_real/gold_people_*.csv`: clothing color and type per person crop (Saniya, Aigerim, Aray);
  - `eval/gold_real/fewshot_examples.json`: the three crops used as few-shot examples, excluded from scoring;
  - `eval/gold/gold_frames_*.csv`: people count per frame;
  - `eval/gold/README.md`: labeling rules and file format;
  - `eval/gold/synthetic/`: synthetic fixtures for tests only.

## 8. Evaluation protocol and final numbers (stage 6)

Full text: `docs/final_protocol.md`. Final table with confidence intervals and the check against earlier tables:
`results/final_table.md` (made by `python -m eval.final_table`, from existing predictions only). Track-level voting
on dense MEVA crops (addendum T80b): `results/track_vote.md` (made by `python -m eval.track_vote_dense`).

**Split** (`docs/stage4/split.json`, split by date, checked by `python -m cv.check_split`): 17 train videos, 10 val
videos, 2 test videos MEVA (2018-03-07 and 2018-03-15, 303 people). No video, date or crop is shared between parts.

- **train:** pseudo-labels, a field is used only where two VLMs agree.
- **val:** the same kind of pseudo-labels, used to pick the epoch (best mean macro-F1) and to fit the confidence temperature (`ml/train.py`).
- **test:** manual gold, majority of 3 labelers. The final table is built once from existing predictions. The test videos were also
  looked at during earlier work (stage 4 tables), see the limits below.
- **Cascade rule, fixed in advance:** the 20 % of crops with the lowest classifier confidence (`min(color, type)`) go
  to the VLM (Qwen3.5-9B, prompt E); the rest stay with the classifier. The 20 % was not tuned.

MEVA test, accuracy with 95 % Wilson interval (colour n = 295, type n = 286; ties between labelers are skipped):

| Method | Colour | Type |
|---|---|---|
| SigLIP separate | 70.5 % [65.1; 75.4] | 54.5 % [48.8; 60.2] |
| SigLIP multi-head | 68.1 % [62.6; 73.2] | 55.2 % [49.5; 60.9] |
| ResNet18 improved | 62.7 % [57.1; 68.0] | 50.0 % [44.2; 55.8] |
| Qwen3.5-9B, all crops (prompt E) | 85.1 % [80.6; 88.7] | 58.0 % [52.3; 63.6] |
| Cascade 20 %: SigLIP separate + Qwen3.5-9B | 78.3 % [73.3; 82.6] | 57.7 % [51.9; 63.3] |
| Cascade 20 %: SigLIP multi-head + Qwen3.5-9B | 76.6 % [71.5; 81.1] | 58.0 % [52.3; 63.6] |
| Cascade 20 %: ResNet18 improved + Qwen3.5-9B | 69.8 % [64.4; 74.8] | 60.1 % [54.4; 65.6] |

ResNet18 improved: predictions on all 303 MEVA test crops came from Aray (`results/cls-improved_meva.jsonl`), so the
row and its cascade are now computed the same way as the other methods. The method field inside that file reads
`cls:vanilla`, not `improved`; which recipe it actually is was only confirmed indirectly, by per-crop latency (see
`results/final_table.md` for the numbers). The weights are available locally too (`models/vanilla_*_improved/`), but
were not needed since Aray's predictions already exist.

Track-level voting on dense MEVA crops (addendum T80b, read-only numbers from existing predictions, no new
inference as part of this README update): voting is a negative or null result — within the bootstrap confidence
interval by track for SigLIP, and worse than the single-crop baseline for Qwen with the K = 3 budget. See
`results/track_vote.md`.

**Limits.** Val has pseudo-labels only, so it shows agreement with the VLMs, not accuracy. The test is two videos
and 303 people, so the intervals are wide and differences of a few points between methods are not proven. Recipes
were not chosen by a fixed rule and the test was looked at before the protocol, so the comparison of methods is
descriptive. The KBTU gold is provisional (two labelers, disputed cases removed), so KBTU numbers are only a check
that the 20 % rule does not break on another scene, not accuracy.

