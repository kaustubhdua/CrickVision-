# Tactical annotation workbench

## Start

Install the optional dashboard dependencies and run locally:

```bash
python -m pip install -e ".[dashboard]"
streamlit run crickvision/dashboard.py
```

Open **Tactical annotation workbench** and select the authorised source clip. The browser UI is local to the Streamlit process; it does not call a hosted AI service. Avoid exposing this single-user dashboard publicly.

## Add annotations

For each delivery, add one or more reviewed events:
- `delivery`: delivery identity and context;
- `field_configuration`: fielder locations/zones and restrictions;
- `bowling_variation`: line, length, pace/spin and delivery family;
- `batter_response`: movement, shot family and intent;
- `outcome`: runs, extras, boundary and dismissal.

Each event records a unique event ID, delivery ID, timestamp, source-video SHA-256, inclusive frame range, annotator and a JSON payload. Use explicit `unknown` or `not_visible` labels where footage does not support a confident annotation. A typed label is not automatically correct: review the exact frame range and preserve annotator identity.

Example field payload:

```json
{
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
  "fielding_restrictions": "powerplay",
  "confidence": "high"
}
```

## Export and graph

The workbench offers:
- `tactical_annotations.jsonl`: source annotations;
- `tactical_event_graph.json`: temporal graph and repeated descriptive signatures.

Keep the source clip and exports together in a controlled dataset directory. The SHA-256 binds the annotations to the exact uploaded source bytes. If the source file changes, re-annotate or explicitly establish a new video ID and hash.

## Important limitations

The workbench is manual annotation infrastructure. It does not detect fielders, identify players, infer line/length, classify shots, or estimate intent automatically. Pattern summaries are descriptive, not causal. Annotation agreement and held-out model benchmarks are required before using the labels to train or evaluate models.
