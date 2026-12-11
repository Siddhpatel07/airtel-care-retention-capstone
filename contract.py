"""Part E1: the extraction contract, defined once.

The same CONTRACT dictionary is serialised into the prompt (build_prompt) and used to
check the reply (check).  There is no second copy of the allowed values anywhere.
Nothing in this file repairs a malformed reply: a bad reply is reported, never fixed.
"""
import json

CONTRACT = {
    "reasoning": {"type": "string", "nullable": False, "note": "one sentence"},
    "customer_name": {"type": "string", "nullable": True},
    "product": {"type": "string", "nullable": True},
    "issue_type": {"type": "string", "nullable": False,
                   "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "nullable": False, "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean", "nullable": False},
    "amount_inr": {"type": "number", "nullable": True, "note": "a boolean is not a number"},
}

INSTRUCTION = "Write only valid JSON following this contract"


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    """Instruction, contract, optional feedback, and last the MESSAGE line."""
    lines = [INSTRUCTION, json.dumps(CONTRACT, indent=2)]
    if feedback:
        lines.append(feedback)
    lines.append("MESSAGE: " + text)
    return "\n".join(lines)


def parse(raw):
    """Strict json.loads. Anything that is not a JSON object raises ValueError."""
    try:
        value = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("reply is not valid JSON (%s)" % exc) from exc
    if not isinstance(value, dict):
        raise ValueError("reply is JSON but not a JSON object")
    return value


_TYPE_CHECKS = {
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
}


def check(result):
    """Return the list of problems (empty list = the reply matches the contract)."""
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key %s" % key)
            continue
        value = result[key]
        if value is None:
            if not rule["nullable"]:
                problems.append("%s must not be null" % key)
            continue
        if not _TYPE_CHECKS[rule["type"]](value):
            problems.append("%s must be a %s" % (key, rule["type"]))
        elif "allowed" in rule and value not in rule["allowed"]:
            problems.append("%s must be one of %s" % (key, ", ".join(rule["allowed"])))
    return problems