"""My own tests for the DATASET.md rules. Run:  pytest -q"""
import datetime as dt
import json
from decimal import Decimal

import pandas as pd
import pytest

from shipfast.api import ApiClient, ApiError
from shipfast.cleaning import clean_shipments
from shipfast.events import delivery_metrics, read_events
from shipfast.parsing import normalize_phone, parse_amount, parse_date, parse_datetime, parse_weight
from shipfast.report import carrier_report


# ---------- T1 · money ----------
@pytest.mark.parametrize("raw, expected", [
    ("125 000", "125000.00"), ("1,250.50", "1250.50"), ("1.250,50", "1250.50"), ("$12.50", "12.50"),
    ("98 000 so'm", "98000.00"), ("12,5", "12.50"), ("125,000", "125000.00"), ("1.250.000", "1250000.00"),
    ("-12.50", "-12.50"), ("1\u00a0250\u202f000 UZS", "1250000.00"),
])
def test_amount_ok(raw, expected):
    assert parse_amount(raw) == Decimal(expected)


@pytest.mark.parametrize("raw", [None, "", "  ", "-", "n/a", "NA", "null", "None"])
def test_amount_empty(raw):
    assert parse_amount(raw) is None


@pytest.mark.parametrize("raw", ["abc", "1,2345", "1234,567", "12,34,567", "1,250.500", "12.", "$"])
def test_amount_invalid(raw):
    with pytest.raises(ValueError):
        parse_amount(raw)


def test_amount_non_strings():
    assert parse_amount(5) == Decimal("5.00")
    assert parse_amount(Decimal("1.5")) == Decimal("1.50")
    with pytest.raises(ValueError):
        parse_amount(Decimal("1.234"))


# ---------- T2 · datetimes and dates ----------
@pytest.mark.parametrize("raw, expected", [
    ("2026-11-03 14:22", dt.datetime(2026, 11, 3, 14, 22)),
    ("2026-11-03T14:22:05", dt.datetime(2026, 11, 3, 14, 22, 5)),
    ("03.11.2026 14:22:05", dt.datetime(2026, 11, 3, 14, 22, 5)),
    ("11/03/2026 14:22", dt.datetime(2026, 11, 3, 14, 22)),
    ("2026-11-03T09:22:05+03:00", dt.datetime(2026, 11, 3, 11, 22, 5)),
    ("2026-11-03T09:22:05Z", dt.datetime(2026, 11, 3, 14, 22, 5)),
    ("1700000000", dt.datetime(2023, 11, 15, 3, 13, 20)),
    ("  2026-11-03 14:22  ", dt.datetime(2026, 11, 3, 14, 22)),
])
def test_datetime_ok(raw, expected):
    result = parse_datetime(raw)
    assert result == expected and result.tzinfo is None


@pytest.mark.parametrize("raw", ["31.11.2026 10:00", "2026-11-03", "yesterday", "12345678"])
def test_datetime_invalid(raw):
    with pytest.raises(ValueError):
        parse_datetime(raw)


def test_date():
    assert parse_date("2026-11-05") == parse_date("05.11.2026") == parse_date("11/05/2026") == dt.date(2026, 11, 5)
    assert parse_date("") is None
    with pytest.raises(ValueError):
        parse_date("31.11.2026")


# ---------- T3 · weight and phone ----------
def test_weight():
    assert parse_weight("1,5") == 1.5
    assert parse_weight("2.25 kg") == 2.25
    assert parse_weight("0.7KG") == 0.7
    assert parse_weight("5 g") == 0.005
    assert parse_weight("") is None
    with pytest.raises(ValueError):
        parse_weight("heavy")


def test_phone():
    assert normalize_phone("+998 90 123 45 67") == "+998901234567"
    assert normalize_phone("8 90 123-45-67") == "+998901234567"
    assert normalize_phone("(90) 123 4567") == "+998901234567"
    assert normalize_phone("n/a") is None
    assert normalize_phone("12345") is None


# ---------- T4 · cleaning ----------
CARRIERS = [{"code": "SWF", "name": "Swift"}, {"code": "ORZ", "name": "Orzu"}]
CITIES = {"Tashkent": ["toshkent", "ташкент"], "Bukhara": ["buxoro"]}
COLS = ["shipment_id", "customer_phone", "carrier_code", "origin_city", "dest_city", "created_at",
        "promised_date", "weight_kg", "cost", "currency", "status", "updated_at"]


def _row(sid, **kw):
    base = dict(shipment_id=sid, customer_phone="90-123-45-67", carrier_code="swf", origin_city=" ТАШКЕНТ ",
                dest_city="buxoro", created_at="2026-11-03 10:00", promised_date="2026-11-05", weight_kg="1,5",
                cost="125 000", currency=" uzs ", status=" in transit ", updated_at="2026-11-03 10:00:00")
    base.update(kw)
    return base


def test_clean_shipments():
    raw = pd.DataFrame([
        _row("SF-1"),
        _row(" "),                                                        # row 2: MISSING_ID
        _row("SF-2", updated_at="2026-11-04 00:00:00"),
        _row("SF-2", cost="-5", updated_at="2026-11-05 00:00:00"),        # row 4: latest and invalid
        _row("SF-3", status="Canceled", updated_at="2026-11-04 00:00:00"),
        _row("SF-3", status="Delivered", updated_at="2026-11-04 00:00:00"),  # tie: later row wins
        _row("SF-4", origin_city="Moscow"),
        _row("SF-5", created_at=""),
    ], columns=COLS)
    clean, rejects = clean_shipments(raw, CARRIERS, CITIES)
    assert list(clean.columns) == COLS
    assert list(clean["shipment_id"]) == ["SF-1", "SF-3"]
    first = clean.iloc[0]
    assert (first["carrier_code"], first["origin_city"], first["dest_city"]) == ("SWF", "Tashkent", "Bukhara")
    assert (first["status"], first["currency"], first["weight_kg"]) == ("in_transit", "UZS", 1.5)
    assert first["cost"] == Decimal("125000.00")
    assert clean.iloc[1]["status"] == "delivered"
    assert rejects.to_dict("records") == [
        {"row": 2, "shipment_id": "", "reason": "MISSING_ID"},
        {"row": 4, "shipment_id": "SF-2", "reason": "BAD_COST"},
        {"row": 7, "shipment_id": "SF-4", "reason": "UNKNOWN_CITY"},
        {"row": 8, "shipment_id": "SF-5", "reason": "BAD_DATE"},
    ]


# ---------- T5 · events ----------
def test_read_events(tmp_path):
    ev = lambda i, ts: json.dumps({"event_id": i, "shipment_id": "SF-1", "type": "delivered", "ts": ts})
    (tmp_path / "2026-11-02.jsonl").write_text("\n".join([
        ev("E2", "2026-11-02T10:00:00+03:00"), "", "[1, 2]", '{"event_id": "E9"', ev("E1", "bad"),
    ]))
    (tmp_path / "2026-11-01.jsonl").write_text(ev("E2", "2026-11-01T00:00:00Z") + "\n" + ev("E3", "2026-11-01T05:00:00+05:00"))
    (tmp_path / "notes.txt").write_text("ignored")
    events, stats = read_events(tmp_path)
    assert stats == {"files": 2, "lines": 6, "bad_lines": 3, "duplicates": 1, "events": 2}
    assert list(events["event_id"]) == ["E2", "E3"]                 # E2 from the earlier file wins
    assert events.iloc[0]["ts"] == dt.datetime(2026, 11, 1, 5, 0)


# ---------- T6 · delivery metrics ----------
def test_delivery_metrics():
    clean = pd.DataFrame({
        "shipment_id": ["SF-1", "SF-2", "SF-3"],
        "created_at": [dt.datetime(2026, 11, 3, 10)] * 3,
        "promised_date": [dt.date(2026, 11, 4), None, dt.date(2026, 11, 4)],
        "status": ["in_transit", "delivered", "cancelled"],
    })
    events = pd.DataFrame({
        "event_id": ["a", "b", "c", "d"],
        "shipment_id": ["SF-1", "SF-1", "SF-2", "SF-3"],
        "type": ["delivered"] * 4,
        "ts": [dt.datetime(2026, 11, 3, 9), dt.datetime(2026, 11, 5, 10), dt.datetime(2026, 11, 3, 12, 30),
               dt.datetime(2026, 11, 3, 12)],
    })
    m = delivery_metrics(clean, events).set_index("shipment_id")
    assert m.loc["SF-1", "delivered_at"] == dt.datetime(2026, 11, 5, 10)   # the event before creation is ignored
    assert m.loc["SF-1", "transit_hours"] == 48.0 and m.loc["SF-1", "on_time"] is False
    assert m.loc["SF-2", "transit_hours"] == 2.5 and m.loc["SF-2", "on_time"] is None
    assert m.loc["SF-3", "delivered_at"] is None


# ---------- T7 · API client (requests.get replaced by a fake) ----------
class FakeResponse:
    def __init__(self, status, body=None, headers=None):
        self.status_code, self._body, self.headers = status, body, headers or {}

    def json(self):
        return self._body


def test_api_retries_and_retry_after(monkeypatch):
    answers = [FakeResponse(503), FakeResponse(429, headers={"Retry-After": "3"}), FakeResponse(200, {"ok": 1})]
    monkeypatch.setattr("shipfast.api.requests.get", lambda *a, **k: answers.pop(0))
    waits = []
    assert ApiClient("http://x", "k", sleep=waits.append).get_json("/a") == {"ok": 1}
    assert waits == [0.5, 3.0]


def test_api_gives_up_and_no_retry_on_404(monkeypatch):
    monkeypatch.setattr("shipfast.api.requests.get", lambda *a, **k: FakeResponse(500))
    waits = []
    with pytest.raises(ApiError) as e:
        ApiClient("http://x", "k", max_retries=2, sleep=waits.append).get_json("/a")
    assert e.value.status == 500 and waits == [0.5, 1.0]

    monkeypatch.setattr("shipfast.api.requests.get", lambda *a, **k: FakeResponse(404))
    with pytest.raises(ApiError) as e:
        ApiClient("http://x", "k", sleep=waits.append).get_json("/a")
    assert e.value.status == 404 and waits == [0.5, 1.0]


def test_api_rates_fallback_and_cache(monkeypatch):
    calls = []

    def fake_get(url, params=None, **kw):
        calls.append(params["date"])
        if params["date"] == "2026-11-20":
            return FakeResponse(200, {"rates": {"UZS": 12800.0}})
        return FakeResponse(404)

    monkeypatch.setattr("shipfast.api.requests.get", fake_get)
    c = ApiClient("http://x", "k", sleep=lambda s: None)
    assert c.get_rate(dt.date(2026, 11, 22), "UZS") == 12800.0
    assert c.get_rate(dt.date(2026, 11, 22), "UZS") == 12800.0
    assert c.get_rate(dt.date(2026, 11, 22), "USD") == 1.0
    assert calls == ["2026-11-22", "2026-11-21", "2026-11-20"]


# ---------- T8 · carrier report ----------
def test_carrier_report():
    clean = pd.DataFrame({
        "shipment_id": ["SF-1", "SF-2", "SF-3"], "carrier_code": ["SWF", "SWF", "SWF"],
        "created_at": [dt.datetime(2026, 11, 3, 10)] * 3, "cost": [Decimal("100.00"), Decimal("12800.00"), Decimal("5.00")],
        "currency": ["USD", "UZS", "USD"], "status": ["delivered", "in_transit", "cancelled"],
    })
    metrics = pd.DataFrame({"shipment_id": ["SF-1", "SF-2", "SF-3"],
                            "delivered_at": [dt.datetime(2026, 11, 4), None, dt.datetime(2026, 11, 4)],
                            "transit_hours": [14.0, None, 14.0], "on_time": [True, None, True]}, dtype=object)
    r = carrier_report(clean, metrics, CARRIERS, lambda d, c: 1.0 if c == "USD" else 12800.0).set_index("carrier_code")
    assert list(r.index) == ["ORZ", "SWF"]
    assert r.loc["SWF", "shipments"] == 2 and r.loc["SWF", "delivered"] == 1
    assert r.loc["SWF", "on_time_rate"] == 1.0 and r.loc["SWF", "avg_transit_hours"] == 14.0
    assert r.loc["SWF", "revenue_usd"] == 101.0
    assert r.loc["ORZ", "on_time_rate"] is None and r.loc["ORZ", "revenue_usd"] == 0.0
