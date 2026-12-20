"""T4: shipment cleaning."""
from __future__ import annotations

import json
import pathlib

import pandas as pd

from .parsing import normalize_phone, parse_amount, parse_date, parse_datetime, parse_weight  # noqa: F401

CLEAN_COLUMNS = ["shipment_id", "customer_phone", "carrier_code", "origin_city", "dest_city", "created_at",
                 "promised_date", "weight_kg", "cost", "currency", "status", "updated_at"]


def load_reference(data_dir) -> tuple[list[dict], dict]:
    """Given: returns (carriers, cities) from carriers.json and cities.json."""
    d = pathlib.Path(data_dir)
    carriers = json.loads((d / "carriers.json").read_text(encoding="utf-8"))["carriers"]
    cities = json.loads((d / "cities.json").read_text(encoding="utf-8"))
    return carriers, cities


def read_shipments(path) -> pd.DataFrame:
    """Given: every column as a string, empty cells as "" (not NaN)."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


REJECT_COLUMNS = ["row", "shipment_id", "reason"]
VALID_STATUSES = {"created", "in_transit", "delivered", "cancelled", "lost"}


def normalize_status(value) -> str:
    """Trim, lower-case, '-' and spaces -> '_', 'canceled' -> 'cancelled'. Validity is checked by the caller."""
    s = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    return "cancelled" if s == "canceled" else s


def build_city_lookup(cities: dict) -> dict:
    """casefolded canonical name or alias -> canonical name."""
    lookup = {}
    for canonical, aliases in cities.items():
        lookup[canonical.strip().casefold()] = canonical
        for alias in aliases or []:
            lookup[str(alias).strip().casefold()] = canonical
    return lookup


def _ok(parse, value):
    """Run a parser. Returns (True, result) or (False, None) when it raises ValueError."""
    try:
        return True, parse(value)
    except ValueError:
        return False, None


def _validate(r: dict, carrier_codes: set, city_lookup: dict):
    """Validate one kept row. Returns (reason, None) or (None, clean_record)."""
    ok_created, created_at = _ok(parse_datetime, r["created_at"])
    ok_promised, promised_date = _ok(parse_date, r["promised_date"])
    if not ok_created or created_at is None or not ok_promised:
        return "BAD_DATE", None

    ok, weight = _ok(parse_weight, r["weight_kg"])
    if not ok or weight is None or weight <= 0:
        return "BAD_WEIGHT", None

    ok, cost = _ok(parse_amount, r["cost"])
    if not ok or cost is None or cost <= 0:
        return "BAD_COST", None

    carrier = r["carrier_code"].strip().upper()
    if carrier not in carrier_codes:
        return "UNKNOWN_CARRIER", None

    origin = city_lookup.get(r["origin_city"].strip().casefold())
    dest = city_lookup.get(r["dest_city"].strip().casefold())
    if origin is None or dest is None:
        return "UNKNOWN_CITY", None

    status = normalize_status(r["status"])
    if status not in VALID_STATUSES:
        return "BAD_STATUS", None

    return None, {
        "shipment_id": r["shipment_id"].strip(),
        "customer_phone": normalize_phone(r["customer_phone"]),
        "carrier_code": carrier,
        "origin_city": origin,
        "dest_city": dest,
        "created_at": created_at,
        "promised_date": promised_date,
        "weight_kg": weight,
        "cost": cost,
        "currency": r["currency"].strip().upper(),
        "status": status,
        "updated_at": parse_datetime(r["updated_at"]),
    }


def clean_shipments(raw: pd.DataFrame, carriers: list[dict], cities: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """T4. Returns (clean, rejects). See TASKS.md for the exact rules, columns and order."""
    carrier_codes = {str(c["code"]).strip().upper() for c in carriers}
    city_lookup = build_city_lookup(cities)

    rejects = []
    latest = {}  # shipment_id -> (updated_at, row number, row dict)
    for n, r in enumerate(raw.fillna("").astype(str).to_dict("records"), start=1):
        sid = r["shipment_id"].strip()
        # Step 1: missing id.
        if not sid:
            rejects.append({"row": n, "shipment_id": "", "reason": "MISSING_ID"})
            continue
        # Step 2: keep the greatest updated_at; on a tie the later row wins (hence ">=").
        updated = parse_datetime(r["updated_at"])
        if sid not in latest or updated >= latest[sid][0]:
            latest[sid] = (updated, n, r)

    # Step 3: validate only the kept (latest) version of every shipment.
    clean = []
    for sid, (_, n, r) in latest.items():
        reason, record = _validate(r, carrier_codes, city_lookup)
        if reason:
            rejects.append({"row": n, "shipment_id": sid, "reason": reason})
        else:
            clean.append(record)

    clean_df = pd.DataFrame(clean, columns=CLEAN_COLUMNS)
    # Keep None (not NaN/NaT) in the optional columns.
    for col in ("customer_phone", "promised_date", "cost"):
        clean_df[col] = clean_df[col].astype(object)
    if len(clean_df):
        clean_df["created_at"] = pd.to_datetime(clean_df["created_at"])
        clean_df["updated_at"] = pd.to_datetime(clean_df["updated_at"])
        clean_df["weight_kg"] = clean_df["weight_kg"].astype(float)
    clean_df = clean_df.sort_values("shipment_id", kind="stable").reset_index(drop=True)

    rejects_df = pd.DataFrame(rejects, columns=REJECT_COLUMNS)
    rejects_df["row"] = rejects_df["row"].astype(int)
    rejects_df = rejects_df.sort_values("row", kind="stable").reset_index(drop=True)
    return clean_df, rejects_df
