"""T1–T3: parsing helpers. Rules: TASKS.md and DATASET.md."""
from __future__ import annotations

import datetime as dt
import re
from decimal import Decimal, InvalidOperation

# Tashkent is UTC+5 all year (no daylight saving).
TASHKENT = dt.timezone(dt.timedelta(hours=5))

# ---------------------------------------------------------------------------
# T1 · money
# ---------------------------------------------------------------------------

# Values that mean "no value" (compared after trimming and lower-casing).
_EMPTY_AMOUNTS = {"", "-", "n/a", "na", "null", "none"}

# Whitespace (incl. U+00A0, U+202F, U+2009), "$" and the currency tokens.
# "so'm" is listed before "som" so the longer token is removed first.
_AMOUNT_NOISE = re.compile(r"\s|\u00a0|\u202f|\u2009|\$|so'm|som|uzs|usd|kzt", re.IGNORECASE)

_GROUPED = re.compile(r"[0-9]{1,3}(?:,[0-9]{3})*")   # "," is a placeholder for the thousands separator


def _check_grouping(integer_part: str, sep: str) -> str:
    """'1.250.000' with sep '.' -> '1250000'. First group 1–3 digits, every later group exactly 3."""
    if not _GROUPED.fullmatch(integer_part.replace(sep, ",")):
        raise ValueError(f"bad thousands grouping: {integer_part!r}")
    return integer_part.replace(sep, "")


def _to_two_decimals(d: Decimal) -> Decimal:
    if not d.is_finite():
        raise ValueError(f"not a finite amount: {d!r}")
    if d.as_tuple().exponent < -2:                      # more than 2 decimals
        raise ValueError(f"more than 2 decimals: {d!r}")
    return d.quantize(Decimal("0.01"))


def parse_amount(value) -> Decimal | None:
    """T1. A money string (or int/Decimal) -> Decimal with exactly 2 decimals, None if empty, ValueError if invalid."""
    if value is None:
        return None
    if isinstance(value, bool):                         # bool is a subclass of int: not money
        raise ValueError(f"not an amount: {value!r}")
    if isinstance(value, int):
        return Decimal(value).quantize(Decimal("0.01"))
    if isinstance(value, Decimal):
        return _to_two_decimals(value)
    if not isinstance(value, str):
        raise ValueError(f"unsupported type: {type(value).__name__}")

    if value.strip().lower() in _EMPTY_AMOUNTS:
        return None

    s = _AMOUNT_NOISE.sub("", value)
    negative = s.startswith("-")
    if negative:
        s = s[1:]
    if not s or not re.fullmatch(r"[0-9.,]+", s) or not s[0].isdigit():
        raise ValueError(f"not an amount: {value!r}")

    has_dot, has_comma = "." in s, "," in s
    if has_dot and has_comma:
        # The separator that comes last is the decimal one; the other is the thousands one.
        dec_sep = "." if s.rfind(".") > s.rfind(",") else ","
        thou_sep = "," if dec_sep == "." else "."
        integer_part, _, frac = s.rpartition(dec_sep)
        if dec_sep in integer_part or not re.fullmatch(r"[0-9]{1,2}", frac):
            raise ValueError(f"bad decimal part: {value!r}")
        integer_part = _check_grouping(integer_part, thou_sep)
    elif has_dot or has_comma:
        sep = "." if has_dot else ","
        parts = s.split(sep)
        if len(parts) == 2 and re.fullmatch(r"[0-9]{1,2}", parts[1]):
            integer_part, frac = parts[0], parts[1]        # decimal separator: "12,50", "12,5"
        elif len(parts) > 2 or len(parts[1]) == 3:
            integer_part, frac = _check_grouping(s, sep), ""   # thousands: "125,000", "1.250.000"
        else:
            raise ValueError(f"ambiguous separator: {value!r}")
    else:
        integer_part, frac = s, ""

    if not integer_part:
        raise ValueError(f"not an amount: {value!r}")
    try:
        d = Decimal(f"{integer_part}.{frac}" if frac else integer_part)
    except InvalidOperation as e:
        raise ValueError(f"not an amount: {value!r}") from e
    return _to_two_decimals(-d if negative else d)


# ---------------------------------------------------------------------------
# T2 · datetimes and dates
# ---------------------------------------------------------------------------

_TIME = r"(?P<H>[0-9]{2}):(?P<M>[0-9]{2})(?::(?P<S>[0-9]{2}))?"
_ISO_DT = re.compile(r"(?P<y>[0-9]{4})-(?P<m>[0-9]{2})-(?P<d>[0-9]{2})[ T]" + _TIME
                     + r"(?P<tz>Z|[+-][0-9]{2}:?[0-9]{2})?", re.IGNORECASE)
_DOT_DT = re.compile(r"(?P<d>[0-9]{2})\.(?P<m>[0-9]{2})\.(?P<y>[0-9]{4})[ T]" + _TIME)
_US_DT = re.compile(r"(?P<m>[0-9]{2})/(?P<d>[0-9]{2})/(?P<y>[0-9]{4})[ T]" + _TIME)
_EPOCH = re.compile(r"[0-9]{9,11}")

_ISO_D = re.compile(r"(?P<y>[0-9]{4})-(?P<m>[0-9]{2})-(?P<d>[0-9]{2})")
_DOT_D = re.compile(r"(?P<d>[0-9]{2})\.(?P<m>[0-9]{2})\.(?P<y>[0-9]{4})")
_US_D = re.compile(r"(?P<m>[0-9]{2})/(?P<d>[0-9]{2})/(?P<y>[0-9]{4})")


def _to_tashkent_naive(aware: dt.datetime) -> dt.datetime:
    return aware.astimezone(TASHKENT).replace(tzinfo=None)


def _parse_offset(tz: str) -> dt.timezone:
    if tz.upper() == "Z":
        return dt.timezone.utc
    sign = -1 if tz[0] == "-" else 1
    digits = tz[1:].replace(":", "")
    hours, minutes = int(digits[:2]), int(digits[2:])
    if hours > 23 or minutes > 59:
        raise ValueError(f"bad UTC offset: {tz!r}")
    return dt.timezone(sign * dt.timedelta(hours=hours, minutes=minutes))


def parse_datetime(value) -> dt.datetime | None:
    """T2. Any supported timestamp -> NAIVE datetime in Tashkent local time (UTC+5). None if empty."""
    if value is None:
        return None
    if isinstance(value, dt.datetime):                  # already a datetime: just normalise it
        return _to_tashkent_naive(value) if value.tzinfo else value
    if isinstance(value, int) and not isinstance(value, bool):
        value = str(value)
    if not isinstance(value, str):
        raise ValueError(f"unsupported type: {type(value).__name__}")

    s = value.strip()
    if not s:
        return None

    if _EPOCH.fullmatch(s):                             # Unix epoch seconds, UTC
        return _to_tashkent_naive(dt.datetime.fromtimestamp(int(s), tz=dt.timezone.utc))

    for pattern in (_ISO_DT, _DOT_DT, _US_DT):
        m = pattern.fullmatch(s)
        if not m:
            continue
        g = m.groupdict()
        # dt.datetime(...) raises ValueError for impossible dates such as 31.11.2026.
        result = dt.datetime(int(g["y"]), int(g["m"]), int(g["d"]),
                             int(g["H"]), int(g["M"]), int(g["S"] or 0))
        if g.get("tz"):
            return _to_tashkent_naive(result.replace(tzinfo=_parse_offset(g["tz"])))
        return result                                   # no zone: already Tashkent local time
    raise ValueError(f"unsupported datetime: {value!r}")


def parse_date(value) -> dt.date | None:
    """T2. YYYY-MM-DD, DD.MM.YYYY or MM/DD/YYYY -> date. None if empty."""
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    if not isinstance(value, str):
        raise ValueError(f"unsupported type: {type(value).__name__}")

    s = value.strip()
    if not s:
        return None
    for pattern in (_ISO_D, _DOT_D, _US_D):
        m = pattern.fullmatch(s)
        if m:
            return dt.date(int(m["y"]), int(m["m"]), int(m["d"]))   # raises ValueError if impossible
    raise ValueError(f"unsupported date: {value!r}")


# ---------------------------------------------------------------------------
# T3 · weight and phone
# ---------------------------------------------------------------------------

_WEIGHT = re.compile(r"(?P<num>-?[0-9]+(?:[.,][0-9]+)?)\s*(?P<unit>kg|g)?", re.IGNORECASE)


def parse_weight(value) -> float | None:
    """T3. '1.5', '1,5', '2.25 kg', '1500g' -> kilograms rounded to 3 decimals. None if empty."""
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return round(float(value), 3)
    if not isinstance(value, str):
        raise ValueError(f"unsupported type: {type(value).__name__}")

    s = value.strip()
    if not s:
        return None
    m = _WEIGHT.fullmatch(s)
    if not m:
        raise ValueError(f"unsupported weight: {value!r}")
    number = Decimal(m["num"].replace(",", "."))
    if (m["unit"] or "kg").lower() == "g":
        number = number / 1000
    return round(float(number), 3)


def normalize_phone(value) -> str | None:
    """T3. Any Uzbek phone spelling -> '+998XXXXXXXXX', or None if it isn't a valid Uzbek number."""
    if value is None:
        return None
    digits = re.sub(r"[^0-9]", "", str(value))
    if len(digits) == 12 and digits.startswith("998"):
        return "+" + digits
    if len(digits) == 9:
        return "+998" + digits
    if len(digits) == 10 and digits.startswith("8"):
        return "+998" + digits[-9:]
    return None
