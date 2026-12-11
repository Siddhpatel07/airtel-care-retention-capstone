import json

import pytest

from contract import CONTRACT, build_prompt, check, clean_for_prompt, parse

GOOD = {"reasoning": "ok", "customer_name": None, "product": None, "issue_type": "billing",
        "urgency": "normal", "refund_requested": False, "amount_inr": 800.0}


def test_clean_for_prompt_removes_bangs_and_extra_spaces():
    assert clean_for_prompt("Help!!  me   now!") == "Help me now"


def test_prompt_ends_with_message_line_and_feedback_comes_before_it():
    prompt = build_prompt("my bill", "Your previous response was invalid: x")
    lines = prompt.split("\n")
    assert lines[-1] == "MESSAGE: my bill"
    assert lines[-2].startswith("Your previous response was invalid:")


def test_prompt_contains_the_contract_serialised_from_the_dictionary():
    assert json.dumps(CONTRACT, indent=2) in build_prompt("x")


def test_parse_is_strict():
    with pytest.raises(ValueError):
        parse("```json\n{}\n```")
    with pytest.raises(ValueError):
        parse("[1, 2]")
    assert parse('{"a": 1}') == {"a": 1}


def test_check_accepts_a_good_reply():
    assert check(GOOD) == []


def test_check_reports_each_kind_of_problem():
    bad = dict(GOOD, urgency="high", amount_inr="INR 800", refund_requested=1)
    del bad["reasoning"]
    problems = " | ".join(check(bad))
    assert "missing key reasoning" in problems
    assert "urgency must be one of" in problems
    assert "amount_inr must be a number" in problems
    assert "refund_requested must be a boolean" in problems


def test_a_boolean_is_not_a_number():
    assert check(dict(GOOD, amount_inr=True)) == ["amount_inr must be a number"]