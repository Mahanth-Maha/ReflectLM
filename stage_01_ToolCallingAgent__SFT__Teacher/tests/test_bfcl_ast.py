import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.bfcl_ast import check_calls, parse_tool_calls

WEATHER = {
    "name": "get_current_weather",
    "parameters": {
        "type": "dict",
        "properties": {"location": {"type": "string"}, "unit": {"type": "string"}},
        "required": ["location"],
    },
}
AREA = {
    "name": "geometry.area",
    "parameters": {
        "type": "dict",
        "properties": {"base": {"type": "float"}, "height": {"type": "integer"}, "dims": {"type": "array", "items": {"type": "integer"}}},
        "required": ["base"],
    },
}
GT_W = [{"get_current_weather": {"location": ["Boston, MA"], "unit": ["", "fahrenheit"]}}]


def call(text, loose=False):
    return parse_tool_calls(text, loose=loose)[0]


def test_parse_basic_and_think_strip():
    t = '<think>maybe <tool_call>{"name":"x","arguments":{}}</tool_call></think>\n<tool_call>{"name": "get_current_weather", "arguments": {"location": "Boston, MA"}}</tool_call>'
    calls = call(t)
    assert len(calls) == 1 and calls[0]["name"] == "get_current_weather"


def test_parse_unclosed_and_string_args():
    calls = call('<tool_call>{"name": "a", "arguments": "{\\"k\\": 1}"}')
    assert calls == [{"name": "a", "arguments": {"k": 1}}]


def test_parse_invalid_json():
    calls, n_blocks, n_bad = parse_tool_calls("<tool_call>{name: a}</tool_call>")
    assert calls == [] and n_blocks == 1 and n_bad == 1


def test_parse_loose_only_when_enabled():
    t = '{"name": "a", "parameters": {"x": 1}}'
    assert call(t) == []
    assert call(t, loose=True) == [{"name": "a", "arguments": {"x": 1}}]
    assert call("The answer is 4.", loose=True) == []


def test_simple_correct_with_optional_omitted():
    ok, _ = check_calls(call('<tool_call>{"name": "get_current_weather", "arguments": {"location": "boston, ma"}}</tool_call>'), GT_W, [WEATHER])
    assert ok


def test_wrong_value_and_unexpected_param():
    ok, why = check_calls([{"name": "get_current_weather", "arguments": {"location": "NYC"}}], GT_W, [WEATHER])
    assert not ok and why == "wrong_value"
    ok, why = check_calls([{"name": "get_current_weather", "arguments": {"location": "Boston, MA", "days": 3}}], GT_W, [WEATHER])
    assert not ok and why == "unexpected_param"


def test_missing_required_and_wrong_function():
    ok, why = check_calls([{"name": "get_current_weather", "arguments": {"unit": "fahrenheit"}}], GT_W, [WEATHER])
    assert not ok and why == "missing_required"
    ok, why = check_calls([{"name": "other", "arguments": {}}], GT_W, [WEATHER])
    assert not ok and why == "wrong_function"


def test_types_int_for_float_ok_float_for_int_bad_bool_bad():
    gt = [{"geometry.area": {"base": [10.0], "height": [5, ""]}}]
    assert check_calls([{"name": "geometry.area", "arguments": {"base": 10, "height": 5}}], gt, [AREA])[0]
    assert check_calls([{"name": "geometry_area", "arguments": {"base": 10}}], gt, [AREA])[0]
    ok, why = check_calls([{"name": "geometry.area", "arguments": {"base": 10, "height": 5.0}}], gt, [AREA])
    assert not ok and why == "type_error"
    ok, why = check_calls([{"name": "geometry.area", "arguments": {"base": True}}], gt, [AREA])
    assert not ok and why == "type_error"


def test_list_values():
    gt = [{"geometry.area": {"base": [1.0], "dims": [[1, 2]]}}]
    assert check_calls([{"name": "geometry.area", "arguments": {"base": 1.0, "dims": [1, 2]}}], gt, [AREA])[0]
    assert not check_calls([{"name": "geometry.area", "arguments": {"base": 1.0, "dims": [2, 1]}}], gt, [AREA])[0]


def test_parallel_unordered_and_count():
    gt = [{"get_current_weather": {"location": ["Boston, MA"]}}, {"get_current_weather": {"location": ["San Francisco, CA"]}}]
    a = {"name": "get_current_weather", "arguments": {"location": "San Francisco, CA"}}
    b = {"name": "get_current_weather", "arguments": {"location": "Boston, MA"}}
    assert check_calls([a, b], gt, [WEATHER])[0]
    ok, why = check_calls([a], gt, [WEATHER])
    assert not ok and why == "wrong_count"
    ok, why = check_calls([a, a], gt, [WEATHER])
    assert not ok


def test_dict_value():
    f = {"name": "book", "parameters": {"type": "dict", "properties": {"opts": {"type": "dict"}}, "required": ["opts"]}}
    gt = [{"book": {"opts": [{"room": ["single"], "nights": [2, ""]}]}}]
    assert check_calls([{"name": "book", "arguments": {"opts": {"room": "Single"}}}], gt, [f])[0]
    assert not check_calls([{"name": "book", "arguments": {"opts": {"room": "double"}}}], gt, [f])[0]
    assert not check_calls([{"name": "book", "arguments": {"opts": {"room": "single", "x": 1}}}], gt, [f])[0]


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in fns:
        fn()
    print(f"{len(fns)} passed")
