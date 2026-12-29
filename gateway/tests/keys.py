"""A throwaway RSA key pair and hand-made JWTs for the gateway tests.

The pair is made at run time by the openssl that comes with Git, because neither `cryptography` nor PyJWT is a dependency of this
project. It lives in a temporary folder, never in the repo, and goes when the process ends, or, if a folder is given, when the
emulator's container is removed (see `Emulator.key_folder` for why it has to live that long).

Being able to sign a token ourselves is what makes the refusal tests mean something: an expired token must be refused although its
signature is right, and that can only be shown with a token signed by the right key.
"""

from __future__ import annotations

import atexit
import base64
import hashlib
import hmac
import json
import os
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any, Optional

_CANDIDATES = (
    r"C:\Program Files\Git\usr\bin\openssl.exe",
    r"C:\Program Files\Git\mingw64\bin\openssl.exe",
    r"C:\Program Files (x86)\Git\usr\bin\openssl.exe",
)


class OpenSSLMissing(RuntimeError):
    pass


def find_openssl() -> str:
    for path in (os.environ.get("OPENSSL"), *(_CANDIDATES if os.name == "nt" else ()), shutil.which("openssl")):
        if path and Path(path).is_file():
            return path
    raise OpenSSLMissing("openssl was not found: install Git for Windows, or set OPENSSL to the program's full path")


def _run(args: list[str], data: bytes = b"") -> bytes:
    done = subprocess.run([find_openssl(), *args], input=data, capture_output=True, timeout=60)
    if done.returncode != 0:
        raise RuntimeError(f"openssl {args[0]} failed: {done.stderr.decode(errors='replace').strip()}")
    return done.stdout


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def unb64url(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def decode(token: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Header and claims, without checking the signature."""
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError(f"not a JWT: {len(parts)} part(s) instead of 3")
    return json.loads(unb64url(parts[0])), json.loads(unb64url(parts[1]))


def _signing_input(header: dict[str, Any], claims: dict[str, Any]) -> str:
    return ".".join(b64url(json.dumps(part, separators=(",", ":")).encode()) for part in (header, claims))


class KeyPair:
    """RSA 2048, PKCS#8 private key and SubjectPublicKeyInfo public key, both PEM."""

    def __init__(self, folder: Optional[Path] = None) -> None:
        if folder is None:
            self._dir = Path(tempfile.mkdtemp(prefix="gateway-test-keys-"))
            atexit.register(self.close)
        else:
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            self._dir = folder
        self._private = self._dir / "private.pem"
        self._public = self._dir / "public.pem"
        if self._private.is_file() and self._public.is_file():
            self.private_pem, self.public_pem = self._private.read_text(encoding="ascii"), self._public.read_text(encoding="ascii")
            return
        self.private_pem = _run(["genpkey", "-algorithm", "RSA", "-pkeyopt", "rsa_keygen_bits:2048"]).decode().replace("\r\n", "\n")
        self.public_pem = _run(["pkey", "-pubout"], self.private_pem.encode()).decode().replace("\r\n", "\n")
        self._private.write_text(self.private_pem, encoding="ascii", newline="\n")
        self._public.write_text(self.public_pem, encoding="ascii", newline="\n")

    def close(self) -> None:
        shutil.rmtree(self._dir, ignore_errors=True)

    def sign_bytes(self, data: bytes) -> bytes:
        return _run(["dgst", "-sha256", "-sign", str(self._private)], data)

    def sign(self, claims: dict[str, Any], header: Optional[dict[str, Any]] = None) -> str:
        text = _signing_input(header or {"alg": "RS256", "typ": "at+JWT"}, claims)
        return f"{text}.{b64url(self.sign_bytes(text.encode()))}"

    def verifies(self, token: str) -> bool:
        """True if this pair's public key accepts the RS256 signature."""
        text, _, signature = token.rpartition(".")
        file = self._dir / f"{uuid.uuid4().hex}.sig"
        file.write_bytes(unb64url(signature))
        try:
            done = subprocess.run(
                [find_openssl(), "dgst", "-sha256", "-verify", str(self._public), "-signature", str(file)],
                input=text.encode(), capture_output=True, timeout=60,
            )
            return done.returncode == 0
        finally:
            file.unlink(missing_ok=True)


def unsigned(claims: dict[str, Any]) -> str:
    """The classic forgery: a token that says it needs no signature."""
    return _signing_input({"alg": "none", "typ": "at+JWT"}, claims) + "."


def signed_with_public_key(claims: dict[str, Any], pair: KeyPair) -> str:
    """The other classic: HS256 with the public key as the secret, for a verifier that believes the token's own `alg`."""
    text = _signing_input({"alg": "HS256", "typ": "at+JWT"}, claims)
    return f"{text}.{b64url(hmac.new(pair.public_pem.encode(), text.encode(), hashlib.sha256).digest())}"


def with_claims(token: str, **changes: Any) -> str:
    """Change the claims but keep the old signature, as somebody without the key would have to."""
    head, _, signature = token.split(".")
    claims = {**decode(token)[1], **changes}
    return f"{head}.{b64url(json.dumps(claims, separators=(',', ':')).encode())}.{signature}"
