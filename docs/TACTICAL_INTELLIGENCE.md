# Tactical intelligence: event graph contract (v1)

## Purpose and scope

CrickVision's tactical intelligence direction is a sequence of evidence-linked observations, not a free-form commentary generator. The graph connects a delivery, the field configuration, bowling variation, batter response and observed outcome. This first implementation builds the graph from **human-reviewed JSONL annotations**. It does not yet infer those events from video.

## Annotation record

One JSON object per line:

```json
{
  "event_id": "match-001-i1-o04-b02-field",
  "delivery_id": "match-001-i1-o04-b02",
  "event_type": "field_configuration",
  "timestamp_ms": 123400,
  "evidence": {
    "video_id": "match-001",
    "video_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "frame_start": 3080,
    "frame_end": 3105
  },
  "payload": {
    "zones": {
      "third_man": 1,
      "deep_third": 0,
      "deep_point": 1,
      "cover": 1,
      "long_off": 0,
      "long_on": 0,
      "deep_midwicket": 1,
      "deep_square_leg": 0,
      "fine_leg": 1
    },
    "fielding_restrictions": "powerplay"
  },
  "annotator": "reviewer-01",
  "annotation_version": 1
}
```

Allowed event types: `delivery`, `field_configuration`, `bowling_variation`, `batter_response`, `outcome`. Each event must include a stable event ID, delivery ID, timestamp, video ID, source-video SHA-256 and inclusive frame range. Payload fields are deliberately task-specific JSON: publish and version a controlled vocabulary before combining annotations from different annotators. Do not encode unknown values as a confident label; use explicit values such as `unknown` or `not_visible`.

Suggested payload vocabularies:
- Field: named fielding zones, fielder count per zone, keeper position, ring/deep classification, fielding restrictions, confidence and visibility.
- Bowling: bowler ID (if verified), arm, pace/spin family, line, length, delivery type, release cues and confidence.
- Batter: batter ID (if verified), stance/footwork, shot family, intent label, contact quality and confidence.
- Outcome: batter runs, extras, wicket, dismissal type, boundary, and whether the event was reviewed/overturned.

The above are schema design suggestions, not labels already inferred by CrickVision.

## Build the graph

Install the project and run:

```bash
crickvision-tactical-graph --annotations annotations.jsonl --output runs/tactical-graph.json
```

The graph includes:
- one node per evidence-linked event;
- temporal-successor edges within each delivery;
- complete delivery signatures where field, bowling, batter and outcome annotations all exist;
- repeated signature counts and up to five example delivery IDs;
- coverage counts and an explicit claims policy.

## Evidence and interpretation rules

A graph edge means only that two annotations are ordered in the same delivery. A repeated signature is an observed co-occurrence, not proof that a field caused a shot or outcome. A counterfactual such as "moving the fielder would have prevented the boundary" is not identified by observational co-occurrence and must not be generated as fact.

Every surfaced insight should link to source video hash, video ID, frame range, delivery ID and annotation version. A user should be able to open the exact clip and inspect the underlying labels. If the source video changes, its hash must change and old evidence references must fail closed.

## Benchmark programme

Use match-disjoint train/validation/test splits and annotate complete deliveries, not random adjacent frames. Keep annotator adjudication and confidence labels.

| Task | Ground truth | Metrics to report |
|---|---|---|
| Event detection | delivery/event type and timestamp interval | event precision, recall, F1; timestamp MAE |
| Field reconstruction | named fielder locations / zone labels per frame or delivery | zone accuracy, per-zone precision/recall, coordinate MAE in calibrated ground coordinates |
| Bowling variation | reviewed delivery labels | macro-F1, per-class precision/recall, confusion matrix |
| Batter response | reviewed response/shot labels | macro-F1, per-class metrics, timestamp error |
| Tactical prediction | held-out future outcome labels | log loss, Brier score, calibration, AUROC/AUPRC where appropriate |
| Tracking | persistent annotated identities | HOTA, DetA, AssA, IDF1 using a documented evaluator |

Report class prevalence, confidence intervals, performance by camera angle/lighting/occlusion, annotation agreement, and all excluded footage. Do not publish a single aggregate score without per-class and per-match breakdowns.

## Counterfactual decision evaluation

The graph builder intentionally does not evaluate alternative field placements or bowling choices. To do that credibly, a later module needs a causal design: define the intervention, account for batter/bowler quality, venue, innings phase, match state, handedness, field restrictions and selection bias; use held-out matches and calibrated uncertainty; compare to randomized or defensible quasi-experimental evidence where available. Until then, label alternative decisions as analyst-generated hypotheses, not measured consequences.

## Current maturity

This graph builder is an annotation-grounded foundation. Automatic field reconstruction, bowling/batter event recognition, tactical prediction, dashboard evidence playback and causal decision evaluation remain separate milestones requiring rights-cleared annotated footage and measured acceptance tests.

## Open-source evaluation references

- [TrackEval](https://github.com/JonathonLuiten/TrackEval) is a reference implementation for multi-object tracking metrics including HOTA, DetA and AssA. Use a pinned revision and preserve its licence/attribution when integrating it; do not reimplement a metric from a secondary summary.
- The existing frame-level IoU benchmark remains useful for detector smoke checks but is not a tactical-event, identity-tracking or field-coordinate benchmark.
