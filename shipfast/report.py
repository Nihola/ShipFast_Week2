"""T8: carrier report."""
from __future__ import annotations

import datetime as dt

import pandas as pd

REPORT_COLUMNS = ["carrier_code", "carrier_name", "shipments", "delivered", "on_time_rate",
                  "avg_transit_hours", "revenue_usd"]


def _missing(v) -> bool:
    return v is None or (not isinstance(v, (str, bool)) and pd.isna(v))


def carrier_report(clean: pd.DataFrame, metrics: pd.DataFrame, carriers: list[dict], get_rate) -> pd.DataFrame:
    """T8. One row per carrier in carriers.json, sorted by carrier_code. get_rate(date, currency) -> float."""
    m = metrics[["shipment_id", "delivered_at", "transit_hours", "on_time"]]
    df = clean.merge(m, on="shipment_id", how="left")
    df = df[df["status"] != "cancelled"]               # cancelled shipments are excluded everywhere

    rate_cache = {}

    def rate(day, currency):
        key = (day, currency)
        if key not in rate_cache:
            rate_cache[key] = get_rate(day, currency)
        return rate_cache[key]

    by_carrier = {code: g for code, g in df.groupby("carrier_code")}
    rows = []
    for c in sorted(carriers, key=lambda c: c["code"]):
        g = by_carrier.get(c["code"], df.iloc[0:0])
        records = g.to_dict("records")

        delivered = [r for r in records if not _missing(r["delivered_at"])]
        judged = [r for r in records if not _missing(r["on_time"])]
        on_time = sum(1 for r in judged if bool(r["on_time"]))
        hours = [float(r["transit_hours"]) for r in delivered if not _missing(r["transit_hours"])]

        revenue = 0.0
        for r in records:
            created = r["created_at"]
            day = created.date() if isinstance(created, dt.datetime) else pd.Timestamp(created).date()
            revenue += float(r["cost"]) / rate(day, r["currency"])

        rows.append({
            "carrier_code": c["code"],
            "carrier_name": c.get("name"),
            "shipments": len(records),
            "delivered": len(delivered),
            "on_time_rate": round(on_time / len(judged), 4) if judged else None,
            "avg_transit_hours": round(sum(hours) / len(hours), 2) if hours else None,
            "revenue_usd": round(revenue, 2),
        })

    out = pd.DataFrame(rows, columns=REPORT_COLUMNS)
    for col in ("on_time_rate", "avg_transit_hours"):   # keep None, not NaN
        out[col] = pd.Series([r[col] for r in rows], dtype=object)
    return out.reset_index(drop=True)
