"""T10: the pipeline.

    python -m shipfast.main --data data --out out --api-url http://localhost:8000 --api-key dev-key [--dsn ...]
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import pathlib
import sys
from collections import Counter

import pandas as pd

from .api import ApiClient
from .cleaning import CLEAN_COLUMNS, clean_shipments, load_reference, read_shipments
from .events import METRIC_COLUMNS, delivery_metrics, read_events
from .report import REPORT_COLUMNS, carrier_report


# ---------------------------------------------------------------------------
# formatting helpers: one cell -> text (None/NaN -> "")
# ---------------------------------------------------------------------------

def _is_missing(v) -> bool:
    if v is None:
        return True
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def fmt_datetime(v) -> str:
    return "" if _is_missing(v) else pd.Timestamp(v).strftime("%Y-%m-%d %H:%M:%S")


def fmt_date(v) -> str:
    if _is_missing(v):
        return ""
    if isinstance(v, dt.datetime):
        v = v.date()
    return v.isoformat()


def fmt_number(decimals: int):
    def fmt(v) -> str:
        return "" if _is_missing(v) else f"{v:.{decimals}f}"
    return fmt


def fmt_bool(v) -> str:
    return "" if _is_missing(v) else ("true" if bool(v) else "false")


def fmt_text(v) -> str:
    return "" if _is_missing(v) else str(v)


def write_csv(df: pd.DataFrame, path: pathlib.Path, columns: list[str], formats: dict) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(columns)
        for r in df[columns].to_dict("records"):
            w.writerow([formats.get(c, fmt_text)(r[c]) for c in columns])


# ---------------------------------------------------------------------------
# the pipeline
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--api-url", required=True)
    ap.add_argument("--api-key", required=True)
    ap.add_argument("--dsn", help="optional: also load the clean shipments into PostgreSQL")
    a = ap.parse_args(argv)

    data = pathlib.Path(a.data)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. reference data + shipments -> clean (T4)
    carriers, cities = load_reference(data)
    raw = read_shipments(data / "shipments.csv")
    clean, rejects = clean_shipments(raw, carriers, cities)

    # 2. events (T5) -> delivery metrics (T6)
    events, event_stats = read_events(data / "events")
    metrics = delivery_metrics(clean, events)

    # 3. carrier report with exchange rates from the API (T7, T8)
    client = ApiClient(a.api_url, a.api_key)
    report = carrier_report(clean, metrics, carriers, client.get_rate)

    # 4. all customers (T7)
    customers = client.get_all_customers()

    # 5. optional load into PostgreSQL (T9)
    if a.dsn:
        from .load import load_shipments          # imported here so psycopg is only needed with --dsn
        load_shipments(clean, a.dsn)

    # outputs
    write_csv(clean, out / "clean_shipments.csv", CLEAN_COLUMNS, {
        "created_at": fmt_datetime, "updated_at": fmt_datetime, "promised_date": fmt_date,
        "weight_kg": fmt_number(3), "cost": fmt_number(2),
    })
    write_csv(rejects, out / "rejects.csv", ["row", "shipment_id", "reason"], {})
    write_csv(metrics, out / "delivery_metrics.csv", METRIC_COLUMNS, {
        "delivered_at": fmt_datetime, "transit_hours": fmt_number(2), "on_time": fmt_bool,
    })
    write_csv(report, out / "carrier_report.csv", REPORT_COLUMNS, {
        "on_time_rate": fmt_number(4), "avg_transit_hours": fmt_number(2), "revenue_usd": fmt_number(2),
    })

    summary = {
        "rows_read": int(len(raw)),
        "clean": int(len(clean)),
        "rejected": int(len(rejects)),
        "rejects_by_reason": dict(sorted(Counter(rejects["reason"]).items())),
        "events": {k: int(v) for k, v in event_stats.items()},
        "customers": len(customers),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
