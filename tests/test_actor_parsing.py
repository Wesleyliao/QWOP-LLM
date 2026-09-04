"""Actor response parsing: structured JSON preferred, strict fallbacks."""

from qwop_llm.actor import content_text, parse_plan_text, plan_json_schema
from qwop_llm.macros import MACRO_NAMES

STEPS = 10


def _plan(*names):
    return '{"actions": [%s]}' % ", ".join(f'"{n}"' for n in names)


def test_plain_json():
    raw = _plan(*(["DRIVE_A", "DRIVE_B"] * 5))
    assert parse_plan_text(raw, STEPS) == ("DRIVE_A", "DRIVE_B") * 5


def test_json_in_markdown_fence():
    raw = "```json\n%s\n```" % _plan(*(MACRO_NAMES[:5] * 2))
    assert parse_plan_text(raw, STEPS) == (MACRO_NAMES[:5] * 2)


def test_json_embedded_in_prose():
    raw = ("Sure! Here is my plan:\n"
           + _plan(*(["COAST"] * 8 + ["DRIVE_A", "DRIVE_B"]))
           + "\nGood luck to me.")
    assert parse_plan_text(raw, STEPS) == (
        "COAST", "COAST", "COAST", "COAST", "COAST", "COAST", "COAST", "COAST",
        "DRIVE_A", "DRIVE_B",
    )


def test_bare_names_with_exact_count_accepted():
    assert parse_plan_text(("DRIVE_A DRIVE_B COAST " * 3) + "DRIVE_A", STEPS) == (
        ("DRIVE_A", "DRIVE_B", "COAST") * 3 + ("DRIVE_A",)
    )


def test_wrong_count_rejected():
    assert parse_plan_text(_plan("DRIVE_A", "DRIVE_B"), STEPS) is None
    assert parse_plan_text("DRIVE_A COAST", STEPS) is None


def test_invalid_name_rejected():
    assert parse_plan_text(_plan(*(["DRIVE_A"] * 9 + ["STEP_UP"])), STEPS) is None


def test_actions_not_a_list_rejected():
    assert parse_plan_text('{"actions": "DRIVE_A"}', STEPS) is None


def test_garbage_rejected():
    assert parse_plan_text("", STEPS) is None
    assert parse_plan_text("I think QWOP is hard.", STEPS) is None


def test_schema_matches_macro_set_and_length():
    schema = plan_json_schema(STEPS)
    items = schema["schema"]["properties"]["actions"]
    assert items["minItems"] == items["maxItems"] == STEPS
    assert items["items"]["enum"] == list(MACRO_NAMES)


def test_content_text_flattens_provider_variants():
    assert content_text("hello") == "hello"
    assert content_text([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]) == "ab"
    assert content_text(None) == ""
