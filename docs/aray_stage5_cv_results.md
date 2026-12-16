# Stage 5 — T42/T43: KBTU CV pipeline results

**Date:** 2026-12-15  
**Owner:** Aray Kumar  
**Run label:** `stage5_scene_a_run01` (local folder name, not a database run ID)  
**Scope:** KBTU Scene A, one staged video. Preliminary integration run.

## Status

T42/T43 generated tracking, zone and event JSON outputs locally. Offline review of the three exported JSON files reproduced all 171 event records with the `detect()` implementation from the supplied `main` archive (type, track ID, zone and time interval). No source video, actual candidate clips, GPU logs or PostgreSQL connection were available for this review. Clip readability, authorised handoff and end-to-end integration remain to be confirmed.

## Configuration

| Component | Setting |
|---|---|
| Detector / tracker | YOLO11s / ByteTrack (reported launch command) |
| Video resolution / source FPS | 2688 × 1520 / 25 |
| Stride / effective sampling rate | 3 / 8.33 FPS |
| Detector confidence threshold | 0.3 (script default) |
| Event dwell / gap / min stay / edge | 3.0 / 1.0 / 0.5 / 1.0 seconds (defaults; reproduced offline) |
| Zones | 1 entrance, 3 object zones |

## Tracking output

| Statistic | Value |
|---|---:|
| Track IDs | 96 |
| Bounding-box observations | 12,421 |
| Distinct sampled frames with tracking observations | 4,003 |
| Latest observation (s) | 488.76 |
| Mean detection confidence (observation-weighted) | 0.6075 |
| Median track duration (s; last minus first observation) | 3.00 |
| Tracks shorter than 1 second | 25 |
| Longest track span (s) | 466.80 |
| Invalid/out-of-frame bounding boxes | 0 |

Track IDs are not unique people. Fragmentation and possible false detections require video review; detection confidence is not accuracy. No tracking ground-truth association is available to calculate IDF1, HOTA or MOTA.

## CV events

| Event type | Count |
|---|---:|
| approach_zone | 54 |
| leave_zone | 54 |
| dwell_in_zone | 29 |
| pickup_or_put_candidate | 22 |
| enter | 6 |
| exit | 6 |
| **Total** | **171** |

22/171 (12.9%) records require VLM; all 22 have clip-path references, representing 140.72 seconds of requested clip intervals including overlap. This is a fraction of CV event records, not an estimate of VLM routing savings or confirmed action accuracy. All 171 have `vlm_status=not_checked`. No actual clip files were inspected. All event IDs are unique, track/zone references resolve, and no event has end before start. One candidate pair shares the same track and interval across two zones.

## Limitations and integration blockers

- Entry/exit heuristics use track boundaries in the entrance zone, so track loss can create false entries/exits. A candidate is generated from an object-zone stay of at least 3 seconds, using up to the first 8 seconds; quick or later actions may be missed. Abandoned-object detection is not implemented by this script.
- Scene A only. Gold log v2 is still pending team approval. Counts (gold: 4 enter, 5 exit, 9 pick_up, 9 put_down, 3 abandoned_object, 1 other) are descriptive, not matched evaluation. No final precision/recall/F1 until matching policy, scope and T68 output are agreed.
- The CV export uses video_id `scene_a` because the local video was renamed. The gold v2 export uses the original source clip stem. Agree on one canonical ID across gold, events, snapshots and predictions before importing/evaluating. Keep original exports unchanged and document the mapping in a local handoff.
- In the supplied main archive, `vlm/batch_describe.py` sets `vlm_status=confirmed` on processed clips but does not fill `vlm_event_type`. T68 must verify the structured action and status semantics before counting confirmed pick_up/put_down events.
- KBTU video, tracks, zone polygons, clips and per-event predictions remain local; transfer only through an approved channel and with confirmed permission. Only aggregates and code belong in the public report.

## Reproduction (PowerShell, from repo root)

```powershell
.\.venv\Scripts\Activate.ps1
$video = 'data/kbtu/scene_a.mp4'
$run = 'kbtu_local/stage5_scene_a_run01'
python cv/draw_zones.py "$video" "$run/zones_kbtu.json"
python cv/run_tracking.py "$video" --out-dir "$run/out" --weights yolo11s.pt --stride 3
python cv/detect_events.py "$run/out/tracks.json" "$run/zones_kbtu.json" "$video" --camera-id D01 --source own --out "$run/events_kbtu.json" --clips-dir "$run/clips"
```

These are the reported local commands; the offline review reproduced the event logic only, not the video inference or encoding. For a rerun use a new run folder or back up the existing run first. Confirm every referenced clip exists and opens locally before T68. T42/T43 output generation is verified; final task acceptance awaits clip verification and handoff. T68 (Sania), database integration (Aigerim), T71 (Sania + Aray) remain separate tasks.


## T36 — ResNet18 Improved classifier predictions (2026-12-15)

**Method:** `cls:improved`; dataset `kbtu`. Two existing single-head ResNet18 checkpoints (color and type), no retraining. This is an additional baseline, not the selected SigLIP fast mode. The reported command used batch 1; the device was not captured in the supplied exports.

| Export check | Result |
|---|---:|
| CSV records / JSONL records | 129 / 129 |
| Unique composite crop keys | 129 |
| Distinct crop_id strings (not globally unique) | 88 |
| Source clips / distinct video-snapshot pairs | 2 / 43 |
| Crops by clip | 53 / 76 |
| status=ok | 129 |
| Color and type labels/confidences matching between exports | 129 / 129 |
| Gender head | Not run; unknown for all 129 in JSONL |
| Exported mean latency for both heads | 53.8 ms/crop |

| Head | Mean confidence | Median confidence | Confidence >= 0.5 |
|---|---:|---:|---:|
| Color | 0.4355 | 0.3877 | 40/129 (31.0%) |
| Type | 0.2874 | 0.2756 | 1/129 (0.8%) |

No crop reaches 0.5 for both heads simultaneously. Black is predicted for 85/129 crops; the most frequent type predictions are jacket (47), shirt (38), sweater (34). These are prediction distributions and confidence statistics, not accuracy, error rates, or evidence of a particular domain gap. The common latency field is an aggregate repeated in each row, not 129 independent timing measurements; hardware and end-to-end latency are unverified. No agreed KBTU crop-label reference was supplied for scoring; the event gold log is not a crop-label reference.

### Reproduction (reported local PowerShell command)

```powershell
python -m ml.predict `
  --model models/vanilla_color_20261208-215226_improved models/vanilla_type_20261208-215342_improved `
  --index kbtu_crops_index.json `
  --out kbtu_local/cls-improved_kbtu.jsonl `
  --csv-out kbtu_local/cls-improved_kbtu.csv `
  --dataset kbtu --method cls:improved --batch 1
```

The CSV and JSONL were inspected offline. The supplied main archive's `load_predictions_file` was run with a mocked database read/write boundary: 129 rows accepted, no validation errors or warnings, 129 prepared SQL statements. Actual PostgreSQL import, foreign references, snapshots and agent responses were not tested. Use `(video_id, snapshot_id, person_idx)` as the crop identity rather than `crop_id` alone. Preserve source video IDs and resolve the Scene A alias consistently across the CV export and database before integration.

### Handoff and remaining work

Transfer the two exports through an approved private channel only if authorised. Database owner can import the JSONL under its own method:

```powershell
python -m database.stage4_loader predictions add kbtu_local/cls-improved_kbtu.jsonl --dataset kbtu --method cls:improved
```

Do not relabel these predictions as `cls:siglip_ft`. The configured agent defaults to SigLIP; if a baseline-only test is explicitly required, use `CLS_METHOD=cls:improved` temporarily and retain the agreed confidence threshold. Low confidence must not be presented as a reliable answer. SigLIP weights or already generated predictions on matching composite crop keys are still required for the planned fast mode; gender scope requires team confirmation. T36 baseline export is verified; planned SigLIP inference/handoff and shared database import remain pending. Accuracy and macro-F1 remain pending the agreed crop reference. No raw images, trajectories, weights, per-crop predictions or source video identifiers are included in this report section.
