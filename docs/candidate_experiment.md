# Candidate coverage experiment (16 December 2026)

Offline analysis on the existing Scene A tracks and zones, against the provisional 31-event merged gold log (18 pick_up/put_down). The original matcher uses type-agnostic one-to-one time matching for candidates, tolerance 3 seconds, no actor or object matching. This is exploratory on the same clip, not an independent test or proof of actual recognition.

| Mode | Total CV events | Candidate count | Sum candidate duration (s) | Matched gold | Recall (temporal proxy) |
|---|---:|---:|---:|---:|---:|
| first (existing) | 171 | 22 | 140.72 | 7/18 | 38.9% |
| full dwell | 171 | 22 | 687.72 | 13/18 | 72.2% |
| sliding 8 s / step 4 s | 314 | 165 | 1259.72 | 18/18 | 100% |

Duration sums overlap and are not unique video duration. Full dwell windows overlap temporally with all 18 gold starts, but one-to-one matching yields only 13. Sliding windows increase candidate count 7.5x; duplicate detections and VLM cost must be measured. VLM was not run for either new mode. Baseline remains default. 21 existing CV tests passed after patch. Do not overwrite existing DB events; event IDs are regenerated for the experiment. No video was accessed for this analysis.
