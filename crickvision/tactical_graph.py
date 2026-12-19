"""Evidence-linked temporal event graphs for manually reviewed cricket analysis.

This module structures observations; it does not infer tactics from pixels or make
causal/counterfactual claims. Each event must carry a video/frame evidence pointer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

EVENT_TYPES = {
    "delivery",
    "field_configuration",
    "bowling_variation",
    "batter_response",
    "outcome",
}
EVENT_ORDER = {
    "delivery": 0,
    "field_configuration": 1,
    "bowling_variation": 2,
    "batter_response": 3,
    "outcome": 4,
}


class TacticalEventError(ValueError):
    """Raised when an event cannot be safely linked to video evidence."""


def _require_string(record: dict[str, Any], key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise TacticalEventError(f"{key} must be a non-empty string")
    return value.strip()


def validate_event(record: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize one evidence-linked event record."""
    if not isinstance(record, dict):
        raise TacticalEventError("each event must be a JSON object")
    event_id = _require_string(record, "event_id")
    delivery_id = _require_string(record, "delivery_id")
    event_type = _require_string(record, "event_type")
    if event_type not in EVENT_TYPES:
        raise TacticalEventError(f"unsupported event_type: {event_type}")
    timestamp = record.get("timestamp_ms")
    if not isinstance(timestamp, (int, float)) or isinstance(timestamp, bool) or timestamp < 0:
        raise TacticalEventError("timestamp_ms must be a non-negative number")
    evidence = record.get("evidence")
    if not isinstance(evidence, dict):
        raise TacticalEventError("evidence must be an object")
    video_id = _require_string(evidence, "video_id")
    video_sha256 = _require_string(evidence, "video_sha256")
    if len(video_sha256) != 64 or any(c not in "0123456789abcdef" for c in video_sha256.lower()):
        raise TacticalEventError("evidence.video_sha256 must be a 64-character SHA-256 hex digest")
    frame_start = evidence.get("frame_start")
    frame_end = evidence.get("frame_end")
    if not isinstance(frame_start, int) or not isinstance(frame_end, int):
        raise TacticalEventError("evidence frame_start and frame_end must be integers")
    if frame_start < 0 or frame_end < frame_start:
        raise TacticalEventError("evidence frame range is invalid")
    payload = record.get("payload", {})
    if not isinstance(payload, dict):
        raise TacticalEventError("payload must be a JSON object")
    return {
        "event_id": event_id,
        "delivery_id": delivery_id,
        "event_type": event_type,
        "timestamp_ms": float(timestamp),
        "evidence": {
            "video_id": video_id,
            "video_sha256": video_sha256.lower(),
            "frame_start": frame_start,
            "frame_end": frame_end,
        },
        "payload": payload,
        "annotator": record.get("annotator"),
        "annotation_version": record.get("annotation_version", 1),
    }


def build_event_graph(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Build a temporal graph and descriptive repeated-pattern summary."""
    events = [validate_event(item) for item in records]
    ids = [event["event_id"] for event in events]
    if len(ids) != len(set(ids)):
        raise TacticalEventError("event_id values must be unique")

    by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        by_delivery[event["delivery_id"]].append(event)

    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    patterns: Counter[str] = Counter()
    pattern_examples: dict[str, list[str]] = defaultdict(list)
    delivery_summaries: list[dict[str, Any]] = []

    for delivery_id in sorted(by_delivery):
        group = sorted(
            by_delivery[delivery_id],
            key=lambda e: (e["timestamp_ms"], EVENT_ORDER[e["event_type"]], e["event_id"]),
        )
        for event in group:
            nodes.append({
                "id": event["event_id"],
                "type": event["event_type"],
                "delivery_id": delivery_id,
                "timestamp_ms": event["timestamp_ms"],
                "payload": event["payload"],
                "evidence": event["evidence"],
                "annotator": event["annotator"],
                "annotation_version": event["annotation_version"],
            })
        for previous, current in zip(group, group[1:]):
            edges.append({
                "source": previous["event_id"],
                "target": current["event_id"],
                "relation": "temporal_successor",
                "delta_ms": current["timestamp_ms"] - previous["timestamp_ms"],
            })

        selected = {
            event["event_type"]: event["payload"]
            for event in group
            if event["event_type"] in {
                "field_configuration", "bowling_variation", "batter_response", "outcome"
            }
        }
        field = selected.get("field_configuration", {})
        bowling = selected.get("bowling_variation", {})
        response = selected.get("batter_response", {})
        outcome = selected.get("outcome", {})
        if all((field, bowling, response, outcome)):
            signature = {
                "field": field,
                "bowling": bowling,
                "response": response,
                "outcome": outcome,
            }
            key = json.dumps(signature, sort_keys=True, separators=(",", ":"))
            pattern_id = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
            patterns[pattern_id] += 1
            if len(pattern_examples[pattern_id]) < 5:
                pattern_examples[pattern_id].append(delivery_id)
            delivery_summaries.append({
                "delivery_id": delivery_id,
                "pattern_id": pattern_id,
                "signature": signature,
            })

    repeated_patterns = [
        {
            "pattern_id": pattern_id,
            "observed_count": count,
            "example_delivery_ids": pattern_examples[pattern_id],
            "signature": next(
                item["signature"] for item in delivery_summaries
                if item["pattern_id"] == pattern_id
            ),
            "interpretation": "descriptive_co_occurrence_not_causal",
        }
        for pattern_id, count in sorted(patterns.items(), key=lambda item: (-item[1], item[0]))
    ]
    return {
        "schema_version": 1,
        "graph_type": "cricket_tactical_temporal_event_graph",
        "nodes": nodes,
        "edges": edges,
        "delivery_summaries": delivery_summaries,
        "repeated_patterns": repeated_patterns,
        "coverage": {
            "events": len(events),
            "deliveries": len(by_delivery),
            "deliveries_with_complete_tactical_signature": len(delivery_summaries),
            "evidence_linked_events": len(events),
        },
        "claims_policy": {
            "source": "human_reviewed_event_annotations",
            "tactical_patterns": "descriptive_co_occurrence_only",
            "counterfactual_decisions": "not_supported_without_a_validated_causal_design",
            "video_inference": "not_performed_by_this_module",
        },
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise TacticalEventError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(item, dict):
                raise TacticalEventError(f"{path}:{line_number}: expected a JSON object")
            records.append(item)
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, type=Path,
                        help="JSONL of manually reviewed tactical event annotations")
    parser.add_argument("--output", required=True, type=Path,
                        help="Output graph JSON")
    args = parser.parse_args()
    try:
        graph = build_event_graph(read_jsonl(args.annotations))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(graph, indent=2, ensure_ascii=False) + "\n",
                               encoding="utf-8")
    except (OSError, TacticalEventError) as exc:
        parser.error(str(exc))
    print(f"Wrote {graph['coverage']['events']} evidence-linked events across "
          f"{graph['coverage']['deliveries']} deliveries to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
