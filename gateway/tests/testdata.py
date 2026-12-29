"""Products, apps and key value maps for the emulator.

The products are the real ones from gateway/products/, copied and given small limits, so that a test reaches a limit after a few calls
and what is tested is still the shape of the real product. The emulator makes the ids and secrets of the clients itself, new ones each
time the data is loaded: a counter left over from an earlier run cannot change a result, and no key is ever in the repo.
(Google's sample file states its own keys; version 2.0.4 lists such a key but answers "Invalid ApiKey" when it is used.)

Small limits use an hour, not a minute, so a slow computer cannot drift into the next window in the middle of a test
(`wait_for_room` keeps a test away from the edge of the hour). Only the tests that must see a window end use a minute.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from keys import KeyPair

PRODUCTS = Path(__file__).resolve().parents[1] / "products"
DEVELOPER = "developer@example.com"

Limit = tuple[int, str]  # (how many, per which unit)
WIDE_REQUESTS: Limit = (1_000_000, "hour")
WIDE_TOKENS: Limit = (1_000_000_000, "hour")


@dataclass(frozen=True)
class Variant:
    """A real product with other limits."""

    base: str
    requests: Optional[Limit] = WIDE_REQUESTS  # None = the product states no limit
    tokens: Optional[Limit] = WIDE_TOKENS
    scopes: Optional[tuple[str, ...]] = None  # None = as in the real product
    gemini: bool = True  # llm products only; False = without the Gemini models


FRONT, LLM = "commentary-partner", "llm-internal"

VARIANTS: dict[str, Variant] = {
    "test-front-wide": Variant(FRONT),
    "test-front-no-scope": Variant(FRONT, scopes=("commentary.read",)),
    "test-front-3-requests": Variant(FRONT, requests=(3, "hour")),
    "test-front-300-tokens": Variant(FRONT, tokens=(300, "hour")),
    "test-front-1000-tokens": Variant(FRONT, tokens=(1000, "hour")),
    "test-front-short": Variant(FRONT, requests=(4, "hour"), tokens=(100, "minute")),
    "test-front-50-requests": Variant(FRONT, requests=(50, "hour")),
    "test-front-5000-tokens": Variant(FRONT, tokens=(5000, "hour")),
    "test-front-no-limits": Variant(FRONT, requests=None, tokens=None),
    "test-llm-no-limits": Variant(LLM, requests=None, tokens=None),
    "test-llm-wide": Variant(LLM),
    "test-llm-own-only": Variant(LLM, gemini=False),
    "test-llm-3-requests": Variant(LLM, requests=(3, "hour")),
    "test-llm-300-tokens": Variant(LLM, tokens=(300, "hour")),
    "test-llm-1000-tokens": Variant(LLM, tokens=(1000, "hour")),
}

# app -> products. A test that uses up a limit has an app to itself, so tests can run in any order.
APPS: dict[str, tuple[str, ...]] = {
    "front": ("test-front-wide",),
    "front-measure": ("test-front-wide",),
    "front-no-scope": ("test-front-no-scope",),
    "front-requests-a": ("test-front-3-requests",),
    "front-requests-b": ("test-front-3-requests",),
    "front-tokens-a": ("test-front-300-tokens",),
    "front-tokens-b": ("test-front-300-tokens",),
    "front-tokens-spoof": ("test-front-300-tokens",),
    "front-tokens-once": ("test-front-1000-tokens",),
    "front-tokens-big": ("test-front-300-tokens",),
    "front-tokens-failed": ("test-front-300-tokens",),
    "front-free": ("commentary-free",),
    "front-short": ("test-front-short",),
    "front-over-requests": ("test-front-50-requests",),
    "front-over-requests-parallel": ("test-front-50-requests",),
    "front-over-tokens": ("test-front-5000-tokens",),
    "front-over-tokens-parallel": ("test-front-5000-tokens",),
    "front-no-limits-requests": ("test-front-no-limits",),
    "front-no-limits-tokens": ("test-front-no-limits",),
    "llm": ("test-llm-wide",),
    "llm-no-limits-requests": ("test-llm-no-limits",),
    "llm-no-limits-tokens": ("test-llm-no-limits",),
    "llm-tokens-unbelievable": ("test-llm-300-tokens",),
    # the real products, nothing changed
    "real-free": ("commentary-free",),
    "real-partner": ("commentary-partner",),
    "real-llm": ("llm-internal",),
    "llm-own-only": ("test-llm-own-only",),
    "llm-requests-a": ("test-llm-3-requests",),
    "llm-requests-b": ("test-llm-3-requests",),
    "llm-tokens-a": ("test-llm-300-tokens",),
    "llm-tokens-b": ("test-llm-300-tokens",),
    "llm-tokens-once": ("test-llm-1000-tokens",),
    "llm-tokens-once-failover": ("test-llm-1000-tokens",),
}


@dataclass(frozen=True)
class App:
    name: str
    client_id: str
    secret: str

    def __repr__(self) -> str:  # keeps the secret out of pytest's output
        return f"App({self.name})"


class TestData:
    __test__ = False  # not a test class, whatever its name says to pytest

    def __init__(self, products: list[dict[str, Any]], config: dict[str, str], keys: Optional[KeyPair] = None):
        self.keys, self.config = keys or KeyPair(), config
        self.apps: dict[str, App] = {}  # filled by `read_credentials` once the emulator has made the keys
        self.real = {p["name"]: p for p in products}
        self.app_products = dict(APPS)
        for name in ("demo-requests", "demo-tokens"):
            if name in self.real:
                self.app_products[name] = (name,)
        if missing := {p for names in APPS.values() for p in names} - self.real.keys() - VARIANTS.keys() | ({FRONT, LLM} - self.real.keys()):
            raise LookupError(f"gateway/products has no {', '.join(sorted(missing))}")
        self.products = [*products, *(vary(self.real[v.base], name, v) for name, v in VARIANTS.items())]

    @property
    def gemini(self) -> str:
        """The Gemini model a service may ask for by name. The backup model is another setting: config["vertex-model"]."""
        return next(m for m in models(self.real[LLM]) if m.startswith("gemini-"))

    @classmethod
    def from_workspace(cls, workspace: Path, keys: Optional[KeyPair] = None) -> "TestData":
        """`build.py local` writes the products (for the emulator's one environment) and the placeholder settings next to the bundles."""
        folder = workspace / "src" / "tests" / "gateway"
        products = json.loads((folder / "products.json").read_text(encoding="utf-8"))
        maps = {m["name"]: m.get("entries", {}) for m in json.loads((folder / "maps.json").read_text(encoding="utf-8"))}
        return cls(products, maps["gateway-config"], keys)

    def read_credentials(self, developerapps: list[dict[str, Any]]) -> None:
        """Takes what the emulator lists after loading. That it makes a key for each app is documented under "Build test resources"."""
        made = {a["name"]: a["credentials"][0] for a in developerapps if a.get("credentials")}
        self.apps = {name: App(name, made[name]["consumerKey"], made[name]["consumerSecret"]) for name in self.app_products}

    def files(self) -> dict[str, list[Any]]:
        """The four files of an emulator test bundle, in the shape of Google's own sample (gcp-samples/apigee-template-repository)."""
        by_name = {p["name"]: p for p in self.products}
        apps = []
        for name, product_names in self.app_products.items():
            scopes = sorted({s for p in product_names for s in by_name[p].get("scopes", [])})
            apps.append({
                "name": name, "developerEmail": DEVELOPER, "callbackUrl": "", "expiryType": "never", "attributes": [],  # without expiryType: HTTP 400
                "apiProducts": list(product_names), "scopes": scopes,
            })
        secret_entries = {"jwt-private-key": self.keys.private_pem, "jwt-public-key": self.keys.public_pem}
        return {
            "products": self.products,
            "developers": [{"email": DEVELOPER, "firstName": "Test", "lastName": "Developer", "userName": "testdeveloper", "attributes": []}],
            "developerapps": apps,
            "maps": [
                {"name": "gateway-keys", "scope": "environment", "environment": "test", "entries": secret_entries},
                {"name": "gateway-config", "scope": "environment", "environment": "test", "entries": self.config},
            ],
        }


# what a product states ------------------------------------------------------------------------------------------------------------

# DESIGN.md: "Limits live in the product, not in the policy, as product-level `quota*` and `llmQuota*` fields."
_FIELDS = {"requests": ("quota", "quotaInterval", "quotaTimeUnit"), "tokens": ("llmQuota", "llmQuotaInterval", "llmQuotaTimeUnit")}
_MODELS = "llm-models"


def real_products() -> dict[str, dict[str, Any]]:
    return {p["name"]: p for p in (json.loads(f.read_text(encoding="utf-8")) for f in sorted(PRODUCTS.glob("*.json")))}


def limit(product: dict[str, Any], kind: str) -> tuple[int, int, str]:
    """(how many, interval, unit) for "requests" or "tokens"."""
    count, interval, unit = _FIELDS[kind]
    return int(product[count]), int(product[interval]), product[unit]


def llm_operations(product: dict[str, Any]) -> list[dict[str, Any]]:
    return product.get("llmOperationGroup", {}).get("operationConfigs", [])


def models(product: dict[str, Any]) -> list[str]:
    """The models a service may ask for: exact names, comma separated."""
    return [m.strip() for row in product.get("attributes", []) if row["name"] == _MODELS for m in row["value"].split(",")]


def vary(product: dict[str, Any], name: str, variant: Variant) -> dict[str, Any]:
    p = copy.deepcopy(product)
    p["name"] = p["displayName"] = name
    for kind, wanted in (("requests", variant.requests), ("tokens", variant.tokens)):
        limit(p, kind)  # a KeyError here means the real product states its limit somewhere else than the design says
        if wanted is None:
            for field in _FIELDS[kind]:
                del p[field]
        else:
            p.update(zip(_FIELDS[kind], (str(wanted[0]), "1", wanted[1])))
    for operation in llm_operations(p):  # repeats the token limit, and wins over it if they differ
        tokens = variant.tokens
        operation["llmTokenQuota"] = {} if tokens is None else {"limit": str(tokens[0]), "interval": "1", "timeUnit": tokens[1]}
    if variant.scopes is not None:
        p["scopes"] = list(variant.scopes)
    if not variant.gemini:
        for row in p.get("attributes", []):
            if row["name"] == _MODELS:
                row["value"] = ",".join(m for m in models(p) if not m.startswith("gemini-"))
    return p


def wait_for_room(seconds: float = 45, now=time.time, sleep=time.sleep) -> None:
    """Return at once, unless the hour ends within `seconds`: then wait for the next one."""
    left = 3600 - now() % 3600
    if left < seconds:
        sleep(left + 1)
