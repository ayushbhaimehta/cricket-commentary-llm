"""The public OpenAPI file: inside what Apigee reads (3.0.x, the OASValidation tables) and in step with the app."""

import copy
import importlib.util
import json
import re
from pathlib import Path

import jsonschema
import pytest
import yaml
from pydantic import ValidationError

from commentary.schema import Event

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("export_openapi", ROOT / "scripts" / "export_openapi.py")
export = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(export)

METHODS = {"get", "post", "put", "patch", "delete", "head", "options", "trace"}
# schema keywords in the "Supported" column of the OASValidation page, plus `description`, which Google's own samples use
POLICY_KEYWORDS = {
    "$ref", "additionalProperties", "allOf", "anyOf", "enum", "exclusiveMaximum", "exclusiveMinimum", "format", "items", "maximum", "minimum",
    "maxItems", "minItems", "maxLength", "minLength", "maxProperties", "minProperties", "multipleOf", "not", "nullable", "oneOf", "pattern",
    "properties", "required", "title", "type", "uniqueItems", "description",
}  # fmt: skip


@pytest.fixture(params=export.USES)
def spec(request):
    """Each variant as a reader sees it: through YAML."""
    return yaml.safe_load(export.render(export.build(use=request.param)))


@pytest.fixture
def public():
    return yaml.safe_load(export.render(export.build()))


def schemas_in(node, inside_schema=False):
    """Every schema object in the document, however deep."""
    if isinstance(node, list):
        for x in node:
            yield from schemas_in(x, inside_schema)
    elif isinstance(node, dict):
        if inside_schema:
            yield node
            for key in ("allOf", "anyOf", "oneOf", "not", "items"):
                yield from schemas_in(node.get(key), True)
            for child in node.get("properties", {}).values():
                yield from schemas_in(child, True)
        else:
            for key, value in node.items():
                if key == "schemas":
                    for child in value.values():
                        yield from schemas_in(child, True)
                else:
                    yield from schemas_in(value, key == "schema")


def as_json_schema(node):
    """OpenAPI 3.0 schema -> plain JSON Schema, for the `jsonschema` package: only `nullable` and exclusive bounds differ."""
    if isinstance(node, list):
        return [as_json_schema(x) for x in node]
    if not isinstance(node, dict):
        return node
    out = {k: as_json_schema(v) for k, v in node.items() if k != "nullable"}
    if node.get("nullable") is True:
        out["type"] = [node["type"], "null"]
    for bound, exclusive in (("minimum", "exclusiveMinimum"), ("maximum", "exclusiveMaximum")):
        if out.pop(exclusive, False) is True:
            out[exclusive] = out.pop(bound)
    return out


def validator(spec, name):
    root = {"$ref": f"#/components/schemas/{name}", "components": {"schemas": as_json_schema(spec["components"]["schemas"])}}
    return jsonschema.Draft202012Validator(root)


def event(**changes):
    """The example event with some fields replaced, e.g. event(outcome="6", over="0.1")."""
    e = copy.deepcopy(export.EXAMPLE_EVENT)
    for key, value in changes.items():
        e["match_context" if key in ("over", "score", "batter", "bowler", "batting_team", "bowling_team") else "delivery"][key] = value
    return e


# --- the document


def test_version_and_nothing_that_only_3_1_has(spec):
    assert spec["openapi"] == "3.0.3"
    found = list(schemas_in(spec))
    assert len(found) > 20
    for s in found:
        assert not s.keys() - POLICY_KEYWORDS, s
        assert "$ref" not in s or len(s) == 1, "3.0 ignores what stands next to a $ref"
        assert isinstance(s.get("type", ""), str) and s.get("type") != "null"
        assert "nullable" not in s or "type" in s
        for key in ("exclusiveMinimum", "exclusiveMaximum", "additionalProperties"):
            assert isinstance(s.get(key, True), bool)
        assert not re.search(r"\(\?", s.get("pattern", ""))
    text = json.dumps(spec)
    for word in ("const", "examples", "example", "prefixItems", "$defs", "webhooks", "jsonSchemaDialect", "patternProperties", "deprecated"):
        assert f'"{word}":' not in text


def test_one_server_and_no_other_feature_the_policy_refuses(spec):
    assert spec["servers"] == [{"url": "https://api.example.com/commentary/v1"}]
    assert "security" not in spec  # OASValidation enforces a sign-in only on the operation
    for path in spec["paths"].values():
        assert set(path) <= METHODS
        for operation in path.values():
            assert not operation.keys() & {"servers", "callbacks", "deprecated"}
            for part in [operation.get("requestBody", {}), *operation["responses"].values()]:
                assert set(part.get("content", {})) <= {"application/json"} and "links" not in part


def test_public_paths_and_sign_in(public):
    assert {p: set(o) for p, o in public["paths"].items()} == {"/lines": {"post"}, "/health": {"get"}}
    line, health = public["paths"]["/lines"]["post"], public["paths"]["/health"]["get"]
    assert line["operationId"] == "create_commentary_line"
    assert line["security"] == [{"oauth2": ["commentary.write"]}] and "security" not in health
    flow = public["components"]["securitySchemes"]["oauth2"]["flows"]["clientCredentials"]
    assert flow["tokenUrl"] == "https://api.example.com/oauth/v1/token" and list(flow["scopes"]) == ["commentary.write"]
    assert set(line["responses"]) == {"200", "400", "401", "403", "429", "502", "503", "504"}
    assert "Retry-After" in line["responses"]["429"]["headers"]
    assert all("X-Request-Id" in r["headers"] for r in line["responses"].values())
    # the inner interface stays inside
    assert "/v1/commentary" not in json.dumps(public) and "X-LLM" not in json.dumps(public) and "/stats" not in public["paths"]
    assert set(public["components"]["schemas"]["Health"]["properties"]) == {"status"}


def test_copy_for_the_validation_policy_has_no_oauth_and_the_same_schemas(public):
    copy_ = export.build(use="validation")
    assert "securitySchemes" not in copy_["components"] and "security" not in json.dumps(copy_["paths"])
    assert copy_["components"]["schemas"] == public["components"]["schemas"]


def test_copy_for_mcp_has_one_tool(public):
    copy_ = export.build(use="mcp")
    assert [o["operationId"] for p in copy_["paths"].values() for o in p.values()] == ["create_commentary_line"]
    assert copy_["paths"]["/lines"] == public["paths"]["/lines"]


def test_every_reference_leads_somewhere(spec):
    names = set(re.findall(r'"#/components/schemas/(\w+)"', json.dumps(spec)))
    assert names and names <= set(spec["components"]["schemas"])


def test_an_agent_is_told_what_every_field_means(public):
    for name in ("Event", "MatchContext", "Delivery", "CommentaryResponse"):
        schema = public["components"]["schemas"][name]
        assert schema["description"]
        assert all("$ref" in p or len(p["description"]) > 20 for p in schema["properties"].values())
    context = public["components"]["schemas"]["MatchContext"]["properties"]
    assert "BEFORE this ball" in context["over"]["description"] and "BEFORE this ball" in context["score"]["description"]
    assert json.dumps(export.EXAMPLE_EVENT) in public["paths"]["/lines"]["post"]["description"]


def test_error_codes_and_statuses_are_those_of_the_design(public):
    design = (ROOT / "gateway" / "DESIGN.md").read_text(encoding="utf-8")
    rows = [line for line in design.split("## Errors made by the gateway")[1].split("\n## ")[0].splitlines() if re.match(r"\| \d{3}", line)]
    by_design = {(s, c) for row in rows for s in re.findall(r"\d{3}", row.split("|")[1]) for c in re.findall(r"`([a-z_]+)`", row)}
    responses = public["paths"]["/lines"]["post"]["responses"]
    ours = {(status, code) for status, r in responses.items() if status != "200" for code in re.findall(r"- `([a-z_]+)`", r["description"])}
    assert len(ours) == 10 and ours <= by_design
    assert set(public["components"]["schemas"]["Error"]["properties"]["error"]["properties"]["code"]["enum"]) <= {c for _, c in by_design}
    error = {"error": {"code": "token_quota_exceeded", "message": "m", "request_id": "r"}}
    assert validator(public, "Error").is_valid(error)
    assert not validator(public, "Error").is_valid({"error": {"code": "token_quota_exceeded", "message": "m"}})


# --- the schema and the app accept and refuse the same events


GOOD = [
    {},
    {"line": None, "length": None, "shot": None, "speed_kmh": None, "batter": None, "bowler": None},
    {"outcome": "wicket", "wicket_type": "run out", "dismissed": "non-striker", "runs": 1},
    {"boundary": False, "runs": None},
    {"speed_kmh": 0},
    {"speed_kmh": 200},
    {"confidence": 0.9},  # a field the app does not know is ignored
]
WRONG = [
    {"outcome": "five"},
    {"outcome": 4},
    {"outcome": None},
    {"line": "sideways"},
    {"length": "half"},
    {"over": "twelve"},
    {"over": "12"},
    {"score": "98-3"},
    {"batting_team": ""},
    {"bowling_team": "x" * 81},
    {"speed_kmh": 201},
    {"speed_kmh": -1},
    {"runs": 8},
    {"runs": 1.5},
    {"shot": "x" * 61},
]


@pytest.mark.parametrize("changes", GOOD)
def test_good_events_pass_the_schema_and_the_app(public, changes):
    validator(public, "Event").validate(event(**changes))
    Event.model_validate(event(**changes))


@pytest.mark.parametrize("changes", WRONG)
def test_wrong_events_fail_the_schema_and_the_app(public, changes):
    assert not validator(public, "Event").is_valid(event(**changes))
    with pytest.raises(ValidationError):
        Event.model_validate(event(**changes))


@pytest.mark.parametrize("part, field", [("match_context", "over"), ("match_context", "score"), ("delivery", "outcome")])
def test_missing_fields_fail_the_schema(public, part, field):
    e = event()
    del e[part][field]
    assert not validator(public, "Event").is_valid(e)
    assert not validator(public, "Event").is_valid({part: e[part]})


TEXT_FIELDS = {"MatchContext": ["batting_team", "bowling_team", "batter", "bowler"], "Delivery": ["shot", "wicket_type", "dismissed"]}


def test_free_text_and_nothing_else_has_the_text_pattern(public):
    schemas = public["components"]["schemas"]
    found = {n: [f for f, p in s.get("properties", {}).items() if p.get("pattern") == export.TEXT_PATTERN] for n, s in schemas.items()}
    assert {n: f for n, f in found.items() if f} == TEXT_FIELDS
    # every request text is closed in one way or another
    for name in ("MatchContext", "Delivery"):
        assert all(p.keys() & {"pattern", "enum"} for p in schemas[name]["properties"].values() if p["type"] == "string")
    # inside the regex subset OASValidation recommends: anchors, one character class, one quantifier
    assert re.fullmatch(r"\^\[\^[^\[\]]+\]\*\$", export.TEXT_PATTERN)


@pytest.mark.parametrize("field", TEXT_FIELDS["MatchContext"] + TEXT_FIELDS["Delivery"])
def test_the_public_interface_refuses_what_the_app_cleans(public, field):
    for text in ("a|b", "<|im_end|>", "a\nb", "a\r\nb", "a\tb", "a\x00b", "a\x7fb", "a\x85b"):
        assert not validator(public, "Event").is_valid(event(**{field: text})), repr(text)
        Event.model_validate(event(**{field: text}))
    for text in ("D'Arcy Short (c)", "Jean-Paul", "\u0dc1\u0dca\u200d\u0dbb\u0dd3", "R\u00f3is\u00edn"):
        assert validator(public, "Event").is_valid(event(**{field: text}))


# --- the 3.1 -> 3.0 conversion


@pytest.mark.parametrize(
    "before, after",
    [
        ({"anyOf": [{"type": "string", "maxLength": 5}, {"type": "null"}], "title": "T"}, {"type": "string", "nullable": True, "maxLength": 5}),
        ({"type": ["integer", "null"]}, {"type": "integer", "nullable": True}),
        ({"anyOf": [{"type": "string", "enum": ["a"]}, {"type": "null"}]}, {"type": "string", "nullable": True, "enum": ["a", None]}),
        ({"type": ["string", "integer"]}, {"anyOf": [{"type": "string"}, {"type": "integer"}]}),
        ({"anyOf": [{"$ref": "#/x"}, {"type": "integer"}, {"type": "null"}]}, {"anyOf": [{"$ref": "#/x"}, {"type": "integer", "nullable": True}]}),
        ({"anyOf": [{"enum": ["a"], "type": "string"}, {"type": "integer"}, {"type": "null"}]},
         {"anyOf": [{"type": "string", "nullable": True, "enum": ["a", None]}, {"type": "integer"}]}),
        ({"const": "x", "type": "string"}, {"type": "string", "enum": ["x"]}),
        ({"type": "number", "exclusiveMinimum": 0.0}, {"type": "number", "minimum": 0, "exclusiveMinimum": True}),
        ({"type": "number", "exclusiveMaximum": 9, "maximum": 5.5}, {"type": "number", "maximum": 5.5}),
        ({"type": "string", "description": "Over.", "examples": ["12.3"]}, {"type": "string", "description": 'Over. Example: "12.3".'}),
        ({"type": "integer", "default": 3}, {"type": "integer", "description": "Default: 3."}),
        ({"type": "string", "default": None}, {"type": "string"}),
        ({"$ref": "#/x", "description": "d"}, {"allOf": [{"$ref": "#/x"}], "description": "d"}),
        ({"type": "array"}, {"type": "array", "items": {}}),
        ({"type": "object", "properties": {"title": {"const": 1, "title": "T"}}}, {"type": "object", "properties": {"title": {"enum": [1]}}}),
    ],
)  # fmt: skip
def test_conversion(before, after):
    kept = copy.deepcopy(before)
    assert export.to_30(before) == after
    assert before == kept


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "null"},
        {"anyOf": [{"$ref": "#/x"}, {"type": "null"}]},
        {"type": "array", "prefixItems": [{"type": "string"}]},
        {"type": "object", "additionalProperties": {"type": "string"}},
        {"type": "string", "format": "binary"},
        {"type": "string", "pattern": "^(?!a)b$"},
        {"type": "string", "pattern": r"^(a)\1$"},
        {"type": "string", "deprecated": True},
    ],
)
def test_conversion_stops_on_what_apigee_cannot_read(schema):
    with pytest.raises(export.CannotExport):
        export.to_30(schema)


def test_a_new_field_must_be_described(monkeypatch):
    monkeypatch.delitem(export.DESCRIPTIONS, "Delivery.shot")
    with pytest.raises(export.CannotExport, match="Delivery.shot"):
        export.build()


# --- the command


def test_the_file_in_the_repository_is_up_to_date():
    assert export.main(["--check"]) == 0


def test_check_finds_an_old_or_missing_file_and_changes_nothing(tmp_path, capsys):
    out = tmp_path / "api" / "commentary.yaml"
    args = ["--out", str(out)]
    assert export.main([*args, "--check"]) == 1 and not out.exists()
    assert export.main(args) == 0 and export.main([*args, "--check"]) == 0
    out.write_bytes(out.read_bytes().replace(b"\n", b"\r\n"))  # what git may do on Windows
    assert export.main([*args, "--check"]) == 0
    old = out.read_text(encoding="utf-8").replace("maximum: 200", "maximum: 180")
    out.write_text(old, encoding="utf-8")
    capsys.readouterr()
    assert export.main([*args, "--check"]) == 1
    assert "maximum: 180" in capsys.readouterr().err and out.read_text(encoding="utf-8") == old


def test_server_changes_the_token_address_too(tmp_path):
    out = tmp_path / "c.yaml"
    assert export.main(["--server", "https://eval.example.org/commentary/v1", "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "https://eval.example.org/oauth/v1/token" in text and "api.example.com" not in text


@pytest.mark.parametrize("server", ["api.example.com/commentary/v1", "https://api.example.com/commentary/v1/", "https://a:b@api.example.com/x", "ftp://api.example.com"])
def test_a_wrong_server_is_refused(server, tmp_path):
    assert export.main(["--server", server, "--out", str(tmp_path / "x.yaml")]) == 2


def test_a_copy_cannot_replace_the_public_file():
    with pytest.raises(SystemExit):
        export.main(["--for", "mcp"])
