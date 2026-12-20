"""T5–T6: tracking events and delivery metrics."""
from __future__ import annotations

import datetime as dt
import json
import pathlib

import pandas as pd

from .parsing import parse_datetime

EVENT_FIELDS = ["event_id", "shipment_id", "type", "ts"]
METRIC_COLUMNS = ["shipment_id", "delivered_at", "transit_hours", "on_time"]


def _is_empty(v) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def _parse_line(line: str):
    """Returns an event dict, or None if the line is a bad line (DATASET.md §3)."""
    try:
        obj = json.loads(line)
    except ValueError:                       # not valid JSON (e.g. a truncated line)
        return None
    if not isinstance(obj, dict):            # JSON, but not an object
        return None
    if any(f not in obj or _is_empty(obj[f]) for f in EVENT_FIELDS):
        return None
    try:
        ts = parse_datetime(obj["ts"])
    except ValueError:
        return None
    if ts is None:
        return None
    return {"event_id": obj["event_id"], "shipment_id": obj["shipment_id"], "type": obj["type"], "ts": ts}


def read_events(folder) -> tuple[pd.DataFrame, dict]:
    """T5. Read every *.jsonl file in folder -> (events DataFrame, stats dict)."""
    files = sorted((p for p in pathlib.Path(folder).glob("*.jsonl") if p.is_file()), key=lambda p: p.name)
    stats = {"files": len(files), "lines": 0, "bad_lines": 0, "duplicates": 0, "events": 0}
    seen = set()
    rows = []

    for path in files:
        with open(path, "rb") as fh:
            for raw_line in fh:
                try:
                    line = raw_line.decode("utf-8")
                except UnicodeDecodeError:
                    line = None
                if line is not None and not line.strip():
                    continue                 # blank line: skipped, not counted
                stats["lines"] += 1
                event = _parse_line(line) if line is not None else None
                if event is None:
                    stats["bad_lines"] += 1
                    continue
                if event["event_id"] in seen:   # keep the first occurrence only
                    stats["duplicates"] += 1
                    continue
                seen.add(event["event_id"])
                rows.append(event)

    events = pd.DataFrame(rows, columns=EVENT_FIELDS)
    events["ts"] = pd.to_datetime(events["ts"])
    events = events.sort_values(["ts", "event_id"], kind="stable").reset_index(drop=True)
    stats["events"] = len(events)
    return events, stats


def delivery_metrics(clean: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """T6. One row per clean shipment: shipment_id, delivered_at, transit_hours, on_time."""
    # Earliest valid delivered event per shipment.
    delivered = events.loc[events["type"] == "delivered", ["shipment_id", "ts"]]
    first_delivery = {}
    if len(delivered):
        created = clean[["shipment_id", "created_at"]].copy()
        created["created_at"] = pd.to_datetime(created["created_at"])
        merged = delivered.merge(created, on="shipment_id", how="inner")
        merged["ts"] = pd.to_datetime(merged["ts"])
        merged = merged[merged["ts"] >= merged["created_at"]]   # ignore events before creation
        first_delivery = merged.groupby("shipment_id")["ts"].min().to_dict()

    rows = []
    for r in clean.to_dict("records"):
        created_at = pd.Timestamp(r["created_at"]).to_pydatetime()
        delivered_at = first_delivery.get(r["shipment_id"])
        if r["status"] == "cancelled" or delivered_at is None or pd.isna(delivered_at):
            delivered_at = None
        else:
            delivered_at = pd.Timestamp(delivered_at).to_pydatetime()

        transit_hours = None
        on_time = None
        if delivered_at is not None:
            transit_hours = round((delivered_at - created_at).total_seconds() / 3600, 2)
            promised = r.get("promised_date")
            if promised is not None and not pd.isna(promised):
                if isinstance(promised, dt.datetime):     # also covers pd.Timestamp
                    promised = promised.date()
                on_time = delivered_at.date() <= promised
        rows.append({"shipment_id": r["shipment_id"], "delivered_at": delivered_at,
                     "transit_hours": transit_hours, "on_time": on_time})

    # dtype=object keeps None as None (instead of NaT/NaN).
    out = pd.DataFrame(rows, columns=METRIC_COLUMNS, dtype=object)
    return out.sort_values("shipment_id", kind="stable").reset_index(drop=True)
