"""Write the OpenAPI file of the public commentary interface, as the API gateway shows it.

    python scripts/export_openapi.py                                    # writes gateway/openapi/commentary.yaml
    python scripts/export_openapi.py --check                            # fails if that file is out of date
    python scripts/export_openapi.py --server https://HOST/commentary/v1 --for mcp --out FILE

The fields and their limits come from the FastAPI app, so they cannot drift from what the app accepts. The paths, the
sign-in and the errors are the gateway's own (gateway/DESIGN.md). FastAPI writes OpenAPI 3.1 and Apigee reads only 3.0,
so the schemas are converted here. The conversion stops with an error on anything Apigee's OASValidation policy lists as
not supported, because such a file fails only when it is deployed:
https://docs.cloud.google.com/apigee/docs/api-platform/reference/policies/oas-validation-policy

--for makes a copy for one reader:
  public      everything; for people, API hub and client generators (default)
  validation  without the OAuth sign-in, because OASValidation lists OAuth `flows` as not supported. Nothing is lost:
              the gateway checks the token in its own policy.
  mcp         only the commentary line, because Apigee turns every operation in the file into a tool for agents
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlsplit

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from commentary.serve.app import create_app  # noqa: E402

OUT = ROOT / "gateway" / "openapi" / "commentary.yaml"
SERVER = "https://api.example.com/commentary/v1"
USES = ("public", "validation", "mcp")

EXAMPLE_EVENT = {
    "match_context": {"batting_team": "India", "bowling_team": "Australia", "over": "12.3", "score": "98/3", "batter": "V Kohli", "bowler": "MA Starc"},
    "delivery": {"speed_kmh": 146.2, "line": "outside off", "length": "full", "shot": "cover drive", "outcome": "4"},
}

# Written for a reader who has only this file, often an AI agent that uses the operation as a tool. Every field needs an
# entry: a new field in the app stops the export until it is described.
DESCRIPTIONS = {
    "Event": "One ball of a cricket match: the match situation before it was bowled, and what happened.",
    "MatchContext": "The match situation just before this ball was bowled.",
    "MatchContext.batting_team": 'Name of the team that is batting, e.g. "India".',
    "MatchContext.bowling_team": 'Name of the team that is bowling, e.g. "Australia".',
    "MatchContext.over": 'Overs and balls bowled BEFORE this ball, written "overs.balls". "12.3" means 12 full overs and 3 balls, so this is '
    "the fourth ball of the thirteenth over. Do not count this ball.",
    "MatchContext.score": 'Score of the batting team BEFORE this ball, written "runs/wickets", e.g. "98/3" for 98 runs and 3 wickets. Do not '
    "add the runs or the wicket of this ball.",
    "MatchContext.batter": 'Name of the batter facing this ball, e.g. "V Kohli". Null or left out if not known.',
    "MatchContext.bowler": 'Name of the bowler, e.g. "MA Starc". Null or left out if not known.',
    "Delivery": "What happened on this ball. Only `outcome` is required. Leave out what you do not know and never guess: every value "
    "given here may be spoken as a fact.",
    "Delivery.speed_kmh": "Speed of the ball in kilometres per hour. Null or left out if not known.",
    "Delivery.line": "Where the ball was, sideways, compared with the stumps. Null or left out if not known.",
    "Delivery.length": "How far up the pitch the ball bounced, from `yorker` (at the batter's feet) to `bouncer` (short and rising high). Null or "
    "left out if not known.",
    "Delivery.shot": 'The shot the batter played or tried, in a few words, e.g. "cover drive". Null or left out if not known.',
    "Delivery.outcome": 'Result of the ball, always a string. "dot" = no run. "1" to "7" = that many runs; "4" and "6" are boundaries unless '
    '`boundary` is false, "5" and "7" happen only with overthrows or when all are run. "wicket" = a batter is out. "wide" and "no-ball" = '
    "an extra to the batting team.",
    "Delivery.wicket_type": 'How the batter got out: "bowled", "caught", "caught and bowled", "lbw", "run out", "stumped" or "hit wicket". Only when '
    '`outcome` is "wicket".',
    "Delivery.dismissed": 'Name of the player who is out, only when that is not the batter facing the ball (a run out). Use "non-striker" if '
    "the name is not known. Null or left out means the batter facing the ball.",
    "Delivery.runs": "Runs completed before the wicket fell, e.g. 1 when the batters were run out going for a second run. Only when "
    '`outcome` is "wicket"; for other balls `outcome` says the runs.',
    "Delivery.boundary": 'False when a "4" or "6" was run or came from overthrows. Null or left out means a normal boundary.',
    "CommentaryResponse": "The commentary line.",
    "CommentaryResponse.text": "One sentence or two of commentary in English, ready to show or speak.",
    "CommentaryResponse.latency_ms": "Time the service took to write the line, in milliseconds.",
    "CommentaryResponse.model": "What wrote the line. `template-fallback` means fixed wording was used, because the model was not available or its "
    "line did not match the event.",
}

# For names and other free text. The app replaces these characters by spaces (commentary/schema.py), because it also gets
# names read from pictures; a client of the public interface is told instead. Only parts of the regex language that
# OASValidation recommends. Some engines let `$` match before a last line break; the app still removes that one.
TEXT_PATTERN = r"^[^<>|\x00-\x1F\x7F-\x9F]*$"

# Only what a client of these two paths can get. `invalid_client`, `invalid_api_key` and `prompt_too_large` in the design
# belong to the token endpoint and to the model gateway behind the app.
ERROR_CODES = {
    "invalid_request": "the body does not match the schema, or a text in it has a line break, `<`, `>` or `|`",
    "invalid_token": "the access token is missing, wrong or expired; get a new one and send the request again",
    "insufficient_scope": "the token does not have the scope `commentary.write`",
    "not_allowed_for_product": "your API product does not include this operation",
    "rate_limited": "too many requests at once",
    "request_quota_exceeded": "your plan's number of requests is used up",
    "token_quota_exceeded": "your plan's number of model tokens is used up",
    "upstream_error": "the commentary service failed",
    "upstream_unavailable": "the commentary service cannot be reached",
    "upstream_timeout": "the commentary service took too long",
    "not_found": "no such path",
    "method_not_allowed": "the path exists, but not with this method",
}
ERROR_STATUS = {
    400: ("The request is not valid. Correct it before you send it again.", ["invalid_request"]),
    401: ("Not signed in.", ["invalid_token"]),
    403: ("Signed in, but not allowed. Sending it again does not help.", ["insufficient_scope", "not_allowed_for_product"]),
    429: ("A limit is reached. Wait for the number of seconds in `Retry-After`.", ["rate_limited", "request_quota_exceeded", "token_quota_exceeded"]),
    502: ("The service failed. Sending the request again is safe.", ["upstream_error"]),
    503: ("The service cannot be reached. Try again later.", ["upstream_unavailable"]),
    504: ("The service took too long. Sending the request again is safe.", ["upstream_timeout"]),
}

# --- OpenAPI 3.1 schema -> 3.0.3 schema, inside what OASValidation supports

FORMATS = {"boolean", "date", "date-time", "double", "email", "float", "int32", "int64", "ipv4", "ipv6", "md5", "sha1", "sha256", "sha512", "string", "uri", "uri-template", "uuid"}
ORDER = [
    "$ref", "allOf", "anyOf", "oneOf", "not", "type", "nullable", "description", "enum", "format", "pattern", "minLength", "maxLength",
    "minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum", "multipleOf", "items", "minItems", "maxItems", "uniqueItems",
    "additionalProperties", "minProperties", "maxProperties", "required", "properties",
]  # fmt: skip
NULL = {"type": "null"}


class CannotExport(ValueError):
    pass


def to_30(schema: dict[str, Any], where: str = "schema") -> dict[str, Any]:
    def stop(why: str) -> CannotExport:
        return CannotExport(f"{where}: {why}")

    s = {k: v for k, v in schema.items() if k != "title"}  # generated from the field name, says nothing new
    nullable = False

    if "$ref" in s and len(s) > 1:  # 3.0 ignores everything next to a $ref
        s["allOf"] = [{"$ref": s.pop("$ref")}, *s.get("allOf", [])]

    if isinstance(s.get("type"), list):
        types = [t for t in s["type"] if t != "null"]
        if len(types) > 1:
            if "anyOf" in s:
                raise stop("several types next to anyOf")
            return to_30({**{k: v for k, v in s.items() if k != "type"}, "anyOf": [{"type": t} for t in s["type"]]}, where)
        nullable = len(types) < len(s["type"])
        s["type"] = types[0] if types else "null"
    for key in ("anyOf", "oneOf"):
        if key not in s:
            continue
        options = [o for o in s[key] if o != NULL]
        if len(options) < len(s[key]):
            # In 3.0 `nullable` works only next to `type`, so the null moves into the first option that has one.
            typed = next((i for i, o in enumerate(options) if "type" in o), None)
            if typed is None:
                raise stop("null together with references only")
            kind = options[typed]["type"]
            options[typed] = {**options[typed], "type": [*(kind if isinstance(kind, list) else [kind]), "null"]}
            if len(options) == 1:  # "this or null" is how pydantic writes Optional: no union needed
                del s[key]
                if (options[0].keys() & s.keys()) - {"title", "description"}:
                    raise stop(f"cannot merge the only option of {key}")
                return to_30({**options[0], **s}, where)
        s[key] = [to_30(o, f"{where}.{key}[{i}]") for i, o in enumerate(options)]

    if "const" in s:
        s["enum"] = [s.pop("const")]
    if nullable:
        s["nullable"] = True
        if "enum" in s and None not in s["enum"]:
            s["enum"] = [*s["enum"], None]  # `nullable` alone does not add null to an enum

    for bound, exclusive, tighter in (("minimum", "exclusiveMinimum", max), ("maximum", "exclusiveMaximum", min)):
        if exclusive in s:  # a number in 3.1, a yes/no next to `minimum` in 3.0
            limit = s.pop(exclusive)
            if bound not in s or tighter(s[bound], limit) == limit:
                s[bound], s[exclusive] = limit, True
        if isinstance(s.get(bound), float) and s[bound].is_integer():
            s[bound] = int(s[bound])

    # OASValidation does not support `example` and does not mention `default`, so both go into the text
    notes = [("Example", v) for v in [*s.pop("examples", []), *([s.pop("example")] if "example" in s else [])]]
    if (default := s.pop("default", None)) is not None:
        notes.append(("Default", default))
    for label, value in notes:
        text = json.dumps(value, ensure_ascii=False)
        if text not in s.get("description", ""):
            s["description"] = f"{s.get('description', '')} {label}: {text}.".strip()

    if s.get("type") == "null":
        raise stop("null as the only type")
    if s.get("format", "string") not in FORMATS:
        raise stop(f"format {s['format']!r} is not supported by OASValidation")
    if re.search(r"\(\?|\\\d", s.get("pattern", "")):
        raise stop("the pattern uses more than Apigee checks before it runs (lookarounds, back references, octal)")
    if not isinstance(s.get("additionalProperties", True), bool):
        raise stop("additionalProperties can only be true or false in OASValidation")
    if s.get("type") == "array":
        s["items"] = to_30(s.get("items", {}), f"{where}[]")  # 3.0 requires `items`
    if "allOf" in s:
        s["allOf"] = [to_30(o, f"{where}.allOf[{i}]") for i, o in enumerate(s["allOf"])]
    if "not" in s:
        s["not"] = to_30(s["not"], f"{where}.not")
    if "properties" in s:
        s["properties"] = {name: to_30(p, f"{where}.{name}") for name, p in s["properties"].items()}
    if unknown := s.keys() - set(ORDER):
        raise stop(f"no OpenAPI 3.0 form, or not supported by OASValidation: {', '.join(sorted(unknown))}")
    return {k: s[k] for k in ORDER if k in s}


# --- the public document

REQUEST_ID = {"description": "Id of this request. Quote it when you report a problem.", "schema": {"type": "string"}}


def _ref(name: str) -> dict[str, str]:
    return {"$ref": f"#/components/schemas/{name}"}


def _refs(node: Any) -> Iterator[str]:
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "$ref":
                yield value.rsplit("/", 1)[-1]
            else:
                yield from _refs(value)
    elif isinstance(node, list):
        for value in node:
            yield from _refs(value)


def _schemas(app_spec: dict[str, Any], event: str, answer: str) -> dict[str, Any]:
    """The two schemas and everything they refer to, converted, with the public descriptions."""
    source, out, todo = app_spec["components"]["schemas"], {}, [event, answer]
    while todo:
        name = todo.pop(0)
        if name in out:
            continue
        out[name] = None  # keeps the order in which they are first mentioned
        described = {**source[name], "description": DESCRIPTIONS.get(name)}
        described["properties"] = {
            field: p if "$ref" in p else {**p, "description": DESCRIPTIONS.get(f"{name}.{field}")} for field, p in source[name]["properties"].items()
        }
        if name != answer:
            # The app ignores fields it does not know. Said outright, because a validator may refuse them when the file is silent.
            described["additionalProperties"] = True
        out[name] = to_30(described, name)
        for field, p in out[name]["properties"].items():
            if name != answer and p.get("type") == "string" and not p.keys() & {"enum", "pattern"}:
                p = {**p, "pattern": TEXT_PATTERN}
                out[name]["properties"][field] = {k: p[k] for k in ORDER if k in p}
        todo += _refs(source[name])

    wanted = set(out) | {f"{n}.{f}" for n, s in out.items() for f, p in s["properties"].items() if "$ref" not in p}
    if missing := wanted - DESCRIPTIONS.keys():
        raise CannotExport(f"describe these in DESCRIPTIONS: {', '.join(sorted(missing))}")
    if stale := DESCRIPTIONS.keys() - wanted:
        raise CannotExport(f"in DESCRIPTIONS but not in the app: {', '.join(sorted(stale))}")
    return out


def _errors(statuses: list[int], only: set[str] | None = None) -> dict[str, Any]:
    out = {}
    for status in statuses:
        text, codes = ERROR_STATUS[status]
        lines = [f"- `{c}`: {ERROR_CODES[c]}" for c in codes if only is None or c in only]
        headers = {"X-Request-Id": REQUEST_ID}
        if status == 429:
            headers["Retry-After"] = {"description": "Seconds to wait before the next request.", "schema": {"type": "integer", "minimum": 0}}
        out[str(status)] = {"description": "\n".join([text, "", *lines]), "headers": headers, "content": {"application/json": {"schema": _ref("Error")}}}
    return out


def build(server: str = SERVER, use: str = "public") -> dict[str, Any]:
    url = urlsplit(server)
    if url.scheme not in ("https", "http") or not url.hostname or url.query or url.fragment or url.username or server.endswith("/"):
        raise CannotExport(f"--server must look like {SERVER}, without a final slash: {server!r}")

    app_spec = create_app().openapi()
    line = app_spec["paths"]["/v1/commentary"]["post"]
    event = line["requestBody"]["content"]["application/json"]["schema"]["$ref"].rsplit("/", 1)[-1]
    answer = line["responses"]["200"]["content"]["application/json"]["schema"]["$ref"].rsplit("/", 1)[-1]
    status = app_spec["components"]["schemas"]["Health"]["properties"]["status"]

    schemas = _schemas(app_spec, event, answer)
    schemas["Error"] = {
        "type": "object",
        "description": "Every error of this interface has this form.",
        "required": ["error"],
        "properties": {
            "error": {
                "type": "object",
                "required": ["code", "message", "request_id"],
                "properties": {
                    "code": {"type": "string", "description": "What went wrong, for programs.", "enum": list(ERROR_CODES)},
                    "message": {"type": "string", "description": "What went wrong, for people. The wording can change."},
                    "request_id": {"type": "string", "description": "The same id as in the `X-Request-Id` header."},
                },
            }
        },
    }

    spec: dict[str, Any] = {
        "openapi": "3.0.3",
        "info": {
            "title": "Cricket Commentary API",
            "version": app_spec["info"]["version"],
            "description": (
                "Turns one ball of a cricket match, given as structured data, into one line of commentary.\n\n"
                "Limits are counted per client, in requests and in model tokens; a normal line uses about 180 tokens. You may send your own "
                "`X-Request-Id` header (1 to 64 letters, digits, dots, dashes or underscores); it comes back in the answer. Other paths "
                "answer 404 (`not_found`) and other methods 405 (`method_not_allowed`)."
            ),
        },
        "servers": [{"url": server}],
        "paths": {
            "/lines": {
                "post": {
                    "operationId": "create_commentary_line",
                    "summary": "Write one line of cricket commentary for one ball",
                    "description": (
                        "Use this to describe a single ball (delivery) of a cricket match in the words of a commentator. Give the match "
                        "situation and what happened on the ball; you get back one line of English text. Call it once for each ball.\n\n"
                        "`over` and `score` are the situation BEFORE the ball: do not add the ball, its runs or its wicket. The result of the "
                        "ball goes in `outcome`. Leave out anything you do not know. Names and other texts must not contain "
                        "line breaks, `<`, `>` or `|`. The line is checked against the event before it is "
                        "returned; if two tries fail the check, you get fixed wording made from the event.\n\n"
                        "It does not look up matches, players or scores, and it does not keep the event. Sending the same event again is "
                        "safe, but each call counts against your limits.\n\n"
                        f"Example of a body: `{json.dumps(EXAMPLE_EVENT)}`"
                    ),
                    # on the operation, because OASValidation does not enforce a sign-in given for the whole file
                    "security": [{"oauth2": ["commentary.write"]}],
                    "requestBody": {"required": True, "description": "The ball to describe.", "content": {"application/json": {"schema": _ref(event)}}},
                    "responses": {
                        "200": {
                            "description": "The commentary line.",
                            "headers": {
                                "X-Request-Id": REQUEST_ID,
                                "X-Guardrail": {
                                    "description": (
                                        "How the line passed the fact check. `pass`: at once. `retry`: on the second try. `fallback`: both tries "
                                        "failed, so fixed wording was used. `backend_error`: no model was available, so fixed wording was used. "
                                        "`off`: not checked."
                                    ),
                                    "schema": {"type": "string", "enum": ["pass", "retry", "fallback", "backend_error", "off"]},
                                },
                            },
                            "content": {"application/json": {"schema": _ref(answer)}},
                        },
                        **_errors([400, 401, 403, 429, 502, 503, 504]),
                    },
                }
            },
            "/health": {
                "get": {
                    "operationId": "get_health",
                    "summary": "Check that the service is running",
                    "description": "For monitoring. Needs no sign-in and does not count against your limits.",
                    "responses": {
                        "200": {
                            "description": "The service is running.",
                            "headers": {"X-Request-Id": REQUEST_ID},
                            "content": {"application/json": {"schema": _ref("Health")}},
                        },
                        **_errors([429, 502, 503, 504], only={"rate_limited", "upstream_error", "upstream_unavailable", "upstream_timeout"}),
                    },
                }
            },
        },
        "components": {
            "securitySchemes": {
                "oauth2": {
                    "type": "oauth2",
                    "description": (
                        "OAuth 2.0 client credentials: send your client id and secret with HTTP Basic to the token URL and use the access token as "
                        "`Authorization: Bearer <token>`. A token works for 30 minutes."
                    ),
                    "flows": {
                        "clientCredentials": {
                            "tokenUrl": f"{url.scheme}://{url.netloc}/oauth/v1/token",
                            "scopes": {"commentary.write": "Create commentary lines"},
                        }
                    },
                }
            },
            "schemas": {
                **schemas,
                "Health": {
                    "type": "object",
                    "required": ["status"],
                    "properties": {
                        "status": to_30({**status, "description": "`degraded`: the service answers, but with fixed wording, because no model can be reached."})
                    },
                },
            },
        },
    }

    if use == "validation":
        del spec["components"]["securitySchemes"]
        for path in spec["paths"].values():
            for operation in path.values():
                operation.pop("security", None)
    elif use == "mcp":
        del spec["paths"]["/health"], spec["components"]["schemas"]["Health"]
    return spec


class _Dumper(yaml.SafeDumper):
    def ignore_aliases(self, data: Any) -> bool:  # a repeated part is written out, not as &id001 / *id001
        return True


_Dumper.add_representer(str, lambda d, s: d.represent_scalar("tag:yaml.org,2002:str", s, style="|" if "\n" in s else None))


def render(spec: dict[str, Any]) -> str:
    head = "# Generated by scripts/export_openapi.py from the FastAPI app. Do not edit: change the app or the script and run it again.\n"
    return head + yaml.dump(spec, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=120)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--server", default=SERVER, help="public address; for MCP the host must be the hostname of the environment group")
    ap.add_argument("--for", dest="use", choices=USES, default="public", help="who reads the file, see above")
    ap.add_argument("--out", type=Path, help="default: gateway/openapi/commentary.yaml, only for --for public")
    ap.add_argument("--check", action="store_true", help="write nothing; exit 1 if the file is missing or out of date")
    a = ap.parse_args(argv)
    if a.out is None and a.use != "public":
        ap.error("--for validation and --for mcp need --out, so that they cannot replace the public file")
    out = a.out or OUT

    try:
        text = render(build(a.server, a.use))
    except CannotExport as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if a.check:
        old = out.read_text(encoding="utf-8") if out.exists() else ""
        if old == text:
            print(f"{out}: up to date")
            return 0
        diff = list(difflib.unified_diff(old.splitlines(), text.splitlines(), "on disk", "from the app", lineterm="", n=1))
        print(f"{out}: {'out of date' if old else 'missing'}; run scripts/export_openapi.py", *diff[:40], sep="\n", file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
