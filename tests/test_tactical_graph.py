from __future__ import annotations

import pytest

from crickvision.tactical_graph import TacticalEventError, build_event_graph

HASH = "a" * 64


def event(event_id: str, kind: str, payload: dict, timestamp: int) -> dict:
    return {
        "event_id": event_id,
        "delivery_id": "match-1-innings-1-over-4-ball-2",
        "event_type": kind,
        "timestamp_ms": timestamp,
        "evidence": {
            "video_id": "match-1",
            "video_sha256": HASH,
            "frame_start": timestamp // 40,
            "frame_end": timestamp // 40 + 2,
        },
        "payload": payload,
        "annotator": "reviewer-01",
    }


def complete_delivery(prefix: str = "") -> list[dict]:
    return [
        event(prefix + "d", "delivery", {"over": 4, "ball": 2}, 1000),
        event(prefix + "f", "field_configuration", {"zones": {"deep_midwicket": 1, "third": 0}}, 1010),
        event(prefix + "b", "bowling_variation", {"line": "wide_off", "length": "short_of_length"}, 1020),
        event(prefix + "r", "batter_response", {"shot": "pull", "intent": "attack"}, 1040),
        event(prefix + "o", "outcome", {"runs": 1, "wicket": False}, 1080),
    ]


def test_graph_links_events_and_reports_descriptive_pattern() -> None:
    first = complete_delivery()
    second = complete_delivery("second-")
    for item in second:
        item["delivery_id"] = "match-2-innings-1-over-2-ball-4"
        item["evidence"]["video_id"] = "match-2"
    graph = build_event_graph(first + second)
    assert graph["coverage"]["events"] == 10
    assert graph["coverage"]["deliveries"] == 2
    assert graph["coverage"]["deliveries_with_complete_tactical_signature"] == 2
    assert len(graph["edges"]) == 8
    assert graph["repeated_patterns"][0]["observed_count"] == 2
    assert graph["repeated_patterns"][0]["interpretation"] == "descriptive_co_occurrence_not_causal"


def test_rejects_missing_evidence_hash() -> None:
    item = complete_delivery()[0]
    item["evidence"]["video_sha256"] = "unknown"
    with pytest.raises(TacticalEventError, match="SHA-256"):
        build_event_graph([item])


def test_rejects_duplicate_event_ids() -> None:
    item = complete_delivery()[0]
    duplicate = dict(item)
    with pytest.raises(TacticalEventError, match="unique"):
        build_event_graph([item, duplicate])


def test_partial_delivery_is_not_counted_as_tactical_pattern() -> None:
    graph = build_event_graph(complete_delivery()[:2])
    assert graph["coverage"]["deliveries_with_complete_tactical_signature"] == 0
    assert graph["repeated_patterns"] == []
