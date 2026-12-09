"""Part A, Task 4: a small schema validator.

validate_record(record, schema) returns a list of (field, rule) pairs, one for every rule a
field breaks. It never changes (normalises) a value: "One-Year" is a violation, not something
we quietly fix. The checks per field run in this order: required, type, min, max, allowed.
"""
from collections import Counter

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING_TOKENS = {"", "NA", "null", "None"}


def is_missing(value):
    """Missing = empty after trimming, or one of the placeholders NA, null, None."""
    return value is None or str(value).strip() in MISSING_TOKENS


def safe_int(value):
    """Return the value as an int, or None if it cannot be converted (never crashes)."""
    try:
        return int(str(value).strip())
    except (ValueError, TypeError):
        return None


def safe_float(value):
    """Return the value as a float, or None if it cannot be converted (never crashes)."""
    try:
        return float(str(value).strip())
    except (ValueError, TypeError):
        return None


def validate_record(record, schema):
    """List of (field, rule) pairs that this record breaks."""
    problems = []
    for field, rules in schema.items():
        value = record.get(field)
        if is_missing(value):
            if rules.get("required"):
                problems.append((field, "required"))
            continue                                   # a missing value stops all further checks on the field
        number = None
        if rules["type"] in ("int", "float"):
            number = safe_int(value) if rules["type"] == "int" else safe_float(value)
            if number is None:
                problems.append((field, "type"))
                continue                               # without a number, min and max cannot be checked
        if "min" in rules and number < rules["min"]:
            problems.append((field, "min"))
        if "max" in rules and number > rules["max"]:
            problems.append((field, "max"))
        if "allowed" in rules and value not in rules["allowed"]:   # exact text, nothing normalised
            problems.append((field, "allowed"))
    return problems


def validate_all(records, schema=SCHEMA):
    """Run the validator on every record. Returns (Counter of (field, rule), rows_with_any_violation)."""
    counts, bad_rows = Counter(), 0
    for record in records:
        problems = validate_record(record, schema)
        counts.update(problems)
        bad_rows += bool(problems)
    return counts, bad_rows