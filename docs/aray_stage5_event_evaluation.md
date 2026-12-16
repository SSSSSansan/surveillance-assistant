# Stage 5 — T71 preliminary event evaluation

Date: 2026-12-16. Scene A only. Input: team handoff, CV-only and CV+VLM exports, 31-event merged gold candidate. Gold metadata still says `revised_by_aray_pending_team_approval`; results are preliminary, not a signed-off benchmark. All four event exports share the same video ID. The 22-candidate subset agrees exactly with the candidate records in the full VLM export.

## Protocol (proposed, not team-approved)

One-to-one maximum-cardinality matching, then minimum total temporal distance, within a single video. For enter/exit, distance is absolute difference of event start times. For object interactions, distance is from gold start time to the CV candidate interval (zero inside it); VLM did not localize the action within that interval. Main illustrative tolerance: 3 s. Additional sensitivity checks: 1 and 5 s. No participant/track or object identity verification; temporal matching can overestimate semantic correctness. Relative time within the same clip is used; camera clock offset is not applied. Gold `other` (1) and `abandoned_object` (3) are outside the supported event types and reported separately. No video or DB was inspected.

## Results at 3 s

| Type | Gold | Pred | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Enter (CV) | 4 | 6 | 4 | 2 | 0 | 66.7% | 100% | 80.0% |
| Exit (CV) | 5 | 6 | 5 | 1 | 0 | 83.3% | 100% | 90.9% |
| Pick up (CV+VLM) | 9 | 6 | 1 | 5 | 8 | 16.7% | 11.1% | 13.3% |
| Put down (CV+VLM) | 9 | 0 | 0 | 0 | 9 | undefined | 0% | 0% |

Candidate screening, pooling pick up and put down without class labels: 7/18 gold interactions matched to 22 candidate windows (38.9% recall). This is temporal screening, not classified action accuracy. VLM confirmed six candidates (all pick up) and rejected sixteen. Confirmation is not proof of correctness. No put down predictions were returned. Candidate interval distance is not action localization error.

## Sensitivity

| Tolerance | Enter TP/Gold | Exit TP/Gold | Pick up TP/Gold | Candidate TP/Gold |
|---|---:|---:|---:|---:|
| 1 s | 2/4 | 3/5 | 1/9 | 5/18 |
| 3 s | 4/4 | 5/5 | 1/9 | 7/18 |
| 5 s | 4/4 | 5/5 | 2/9 | 11/18 |

## Reproduction

From repository root with existing CV/ML environment (numpy and scipy):

```powershell
python eval/evaluate_stage5_events.py --handoff kbtu_local/handoff --tolerance 3 --out kbtu_local/t71_metrics.json
```

Run with 1 and 5 seconds for sensitivity. No database writes. Keep input and detailed match output local. Team must approve the reference and matching rule, and verify actor/object correctness and actual temporal localization on permitted evidence before reporting final quality. Results are specific to this small staged clip. Handoff documentation also indicates a schema/loader change is required for the new VLM prompt variant; real PostgreSQL import was not verified here.
