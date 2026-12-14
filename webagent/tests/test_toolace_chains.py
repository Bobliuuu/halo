from webagent.data.build_toolace_chains import fix_schema, norm_name, parse_calls


def test_fix_schema_maps_python_types_recursively():
    raw = {"type": "dict", "properties": {
        "n": {"type": "int"}, "x": {"type": "float"}, "tags": {"type": "list", "items": {"type": "str"}},
        "meta": {"type": "dict", "properties": {"ok": {"type": "bool"}, "any": {"type": "any"}}}},
        "required": None}
    assert fix_schema(raw) == {"type": "object", "properties": {
        "n": {"type": "integer"}, "x": {"type": "number"}, "tags": {"type": "array", "items": {"type": "string"}},
        "meta": {"type": "object", "properties": {"ok": {"type": "boolean"}, "any": {}}}}}


def test_parse_calls_and_names():
    assert parse_calls('[Get Zip(country="us", n=2), Other(x=[1, 2])]') == [("Get Zip", {"country": "us", "n": 2}),
                                                                         ("Other", {"x": [1, 2]})]
    assert parse_calls("Here are your quotes") is None
    assert norm_name("Get Zip Code Information") == "Get_Zip_Code_Information"
