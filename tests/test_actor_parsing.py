"""Actor response parsing: structured JSON preferred, strict fallbacks."""

from qwop_llm.actor import content_text, parse_plan_text, plan_json_schema

STEPS = 10


def test_plain_json():
    raw = '{"actions": ["C", "C", "E", "E", "E", "C", "C", "E", "E", "E"]}'
    assert parse_plan_text(raw, STEPS) == (2, 2, 4, 4, 4, 2, 2, 4, 4, 4)


def test_json_in_markdown_fence():
    raw = '```json\n{"actions": ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]}\n```'
    assert parse_plan_text(raw, STEPS) == tuple(range(10))


def test_json_embedded_in_prose():
    raw = ('Sure! Here is my plan:\n'
           '{"actions": ["K", "K", "K", "K", "K", "D", "D", "D", "D", "D"]}\n'
           'Good luck to me.')
    assert parse_plan_text(raw, STEPS) == (10, 10, 10, 10, 10, 3, 3, 3, 3, 3)


def test_bare_letters_with_exact_count_accepted():
    assert parse_plan_text("C C E E E C C E E E", STEPS) == (2, 2, 4, 4, 4, 2, 2, 4, 4, 4)


def test_lowercase_letters_normalized():
    assert parse_plan_text('{"actions": ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]}',
                           STEPS) == tuple(range(10))


def test_wrong_count_rejected():
    assert parse_plan_text('{"actions": ["C", "C"]}', STEPS) is None
    assert parse_plan_text("C C", STEPS) is None


def test_invalid_label_rejected():
    assert parse_plan_text(
        '{"actions": ["C", "C", "Z", "E", "E", "C", "C", "E", "E", "E"]}', STEPS
    ) is None


def test_actions_not_a_list_rejected():
    assert parse_plan_text('{"actions": "CCCEEECC"}', STEPS) is None


def test_garbage_rejected():
    assert parse_plan_text("", STEPS) is None
    assert parse_plan_text("I think QWOP is hard.", STEPS) is None


def test_schema_matches_letter_set_and_length():
    schema = plan_json_schema(STEPS)
    items = schema["schema"]["properties"]["actions"]
    assert items["minItems"] == items["maxItems"] == STEPS
    assert items["items"]["enum"] == list("ABCDEFGHIJK")


def test_content_text_flattens_provider_variants():
    assert content_text("hello") == "hello"
    assert content_text([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]) == "ab"
    assert content_text(None) == ""
