"""WorldQuant BRAIN API client.

* Sign-in: GET /captcha → solve ALTCHA proof-of-work → POST /authentication with Basic auth.
  The session cookie is kept in the store so sign-in (and its captcha) happens rarely.
* Identity step-up: a 401 that carries a Persona ``inquiry`` means the person must finish a
  check in their browser; we surface the URL and later close it with POST /authentication/persona.
* Asynchronous resources (simulations, checks, recordsets, submit) answer with ``Retry-After``
  until ready; ``poll()`` honours it.
* Versioning is in the Accept header (``application/json;version=N``).
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qs, urljoin, urlsplit

import httpx

from .store import Store

API = "https://api.worldquantbrain.com"
PLATFORM = "https://platform.worldquantbrain.com"
log = logging.getLogger("alphaforge.brain")


class BrainError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, body: Any = None):
        super().__init__(message)
        self.status = status
        self.body = body

    @property
    def detail(self) -> str | None:
        return self.body.get("detail") if isinstance(self.body, dict) else None


class NotSignedIn(BrainError):
    pass


class VerificationRequired(BrainError):
    def __init__(self, inquiry: str, url: str):
        super().__init__("BRAIN needs you to verify your identity in the browser.", 401)
        self.inquiry = inquiry
        self.url = url


# ---------------------------------------------------------------- ALTCHA

def solve_altcha(ch: dict[str, Any]) -> str:
    """Find n such that sha256(salt + str(n)) == challenge; return the encoded captcha value."""
    if str(ch.get("algorithm", "SHA-256")).upper() != "SHA-256":
        raise BrainError(f"Unsupported captcha algorithm {ch.get('algorithm')}")
    salt = str(ch["salt"]).encode()
    target = bytes.fromhex(str(ch["challenge"]))
    limit = int(ch.get("maxnumber", 1_000_000))
    base = hashlib.sha256(salt)
    started = time.monotonic()
    for n in range(limit + 1):
        h = base.copy()
        h.update(str(n).encode())
        if h.digest() == target:
            payload = {"algorithm": "SHA-256", "challenge": ch["challenge"], "number": n,
                       "salt": ch["salt"], "signature": ch.get("signature", ""),
                       "took": int((time.monotonic() - started) * 1000)}
            compact = json.dumps(payload, separators=(",", ":"), sort_keys=True)
            return base64.b64encode(compact.encode()).decode()
    raise BrainError("Captcha had no solution — BRAIN may have changed its sign-in.")


# ---------------------------------------------------------------- client

@dataclass
class Session:
    signed_in: bool
    user_id: str | None = None
    permissions: tuple[str, ...] = ()
    expires_at: float | None = None
    verification_url: str | None = None
    inquiry: str | None = None
    message: str | None = None

    @property
    def can_multi(self) -> bool:
        return "MULTI_SIMULATION" in self.permissions


class Brain:
    def __init__(self, store: Store, base_url: str = API, transport: httpx.AsyncBaseTransport | None = None):
        self.store = store
        self.base_url = base_url
        self.http = httpx.AsyncClient(base_url=base_url, timeout=httpx.Timeout(60, connect=20),
                                      transport=transport, follow_redirects=False,
                                      headers={"User-Agent": "alphaforge/0.1"})
        self._load_cookies()
        self.session = Session(False)
        self._gate = asyncio.Semaphore(6)      # concurrent HTTP calls, independent of sim slots

    async def close(self) -> None:
        await self.http.aclose()

    # -- cookies persist across restarts so we rarely need a captcha
    def _load_cookies(self) -> None:
        for c in self.store.get("brain.cookies", []):
            self.http.cookies.set(c["name"], c["value"], domain=c.get("domain") or "", path=c.get("path") or "/")

    def _save_cookies(self) -> None:
        jar = [{"name": c.name, "value": c.value, "domain": c.domain, "path": c.path} for c in self.http.cookies.jar]
        self.store.put("brain.cookies", jar)

    # -- core request
    async def request(self, method: str, path: str, *, json_body: Any = None, params: dict | None = None,
                      version: str | None = None, auth: tuple[str, str] | None = None,
                      ok: tuple[int, ...] = ()) -> httpx.Response:
        headers = {"Accept": f"application/json;version={version}"} if version else {}
        backoff = 5.0
        for attempt in range(8):
            async with self._gate:
                try:
                    r = await self.http.request(method, path, json=json_body, params=params,
                                                headers=headers, auth=auth)
                except httpx.TransportError as e:
                    if attempt == 7:
                        raise BrainError(f"{method} {path}: network error {e}") from e
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2, 120)
                    continue
            if r.status_code in ok or r.status_code < 400:
                if r.cookies:
                    self._save_cookies()
                return r
            if r.status_code == 401:
                inquiry, url = self._persona(r)
                if inquiry:
                    raise VerificationRequired(inquiry, url)
                self.session = Session(False, message="Session expired — sign in again.")
                raise NotSignedIn(f"{method} {path}: not signed in", 401, _body(r))
            if r.status_code == 429 or r.status_code >= 500:
                wait = float(r.headers.get("Retry-After") or backoff)
                log.warning("%s %s → %s, retrying in %.0fs", method, path, r.status_code, wait)
                await asyncio.sleep(min(wait, 300))
                backoff = min(backoff * 2, 300)
                continue
            raise BrainError(f"{method} {path} → {r.status_code}: {_body(r)}", r.status_code, _body(r))
        raise BrainError(f"{method} {path}: gave up after retries")

    async def poll(self, path: str, *, version: str | None = None, patience: float = 3600) -> Any:
        """GET an asynchronous resource until it stops answering with Retry-After."""
        deadline = time.monotonic() + patience
        while True:
            r = await self.request("GET", path, version=version)
            retry = r.headers.get("Retry-After")
            if retry and float(retry) > 0:
                if time.monotonic() > deadline:
                    raise BrainError(f"GET {path}: still not ready after {patience:.0f}s")
                await asyncio.sleep(max(1.0, float(retry)))
                continue
            return _body(r)

    def _persona(self, r: httpx.Response) -> tuple[str | None, str]:
        loc = r.headers.get("Location")
        if loc:
            inq = parse_qs(urlsplit(loc).query).get("inquiry", [""])[0]
            if inq:
                return inq, urljoin(self.base_url, loc)
        b = _body(r)
        inq = b.get("inquiry") if isinstance(b, dict) else None
        if inq:
            return inq, urljoin(self.base_url, f"/authentication/persona?inquiry={inq}")
        return None, ""

    # -- authentication
    def _session_from(self, body: dict) -> Session:
        token = body.get("token") or {}
        exp = token.get("expiry")
        return Session(True, (body.get("user") or {}).get("id"), tuple(body.get("permissions") or ()),
                       time.time() + float(exp) if exp else None)

    async def status(self) -> Session:
        try:
            r = await self.request("GET", "/authentication", ok=(204,))
        except VerificationRequired as v:
            self.session = Session(False, verification_url=v.url, inquiry=v.inquiry, message=str(v))
            return self.session
        except NotSignedIn:
            self.session = Session(False)
            return self.session
        body = _body(r)
        self.session = self._session_from(body) if r.status_code == 200 and isinstance(body, dict) and body.get("user") else Session(False)
        return self.session

    async def sign_in(self, email: str, password: str) -> Session:
        r = await self.request("GET", "/captcha")
        captcha = await asyncio.to_thread(solve_altcha, _body(r))
        try:
            r = await self.request("POST", "/authentication", json_body={"captcha": captcha}, auth=(email, password))
        except VerificationRequired as v:
            self.session = Session(False, verification_url=v.url, inquiry=v.inquiry, message=str(v))
            return self.session
        except NotSignedIn as e:
            self.session = Session(False, message=_auth_message(e.detail))
            return self.session
        except BrainError as e:
            if e.status in (400, 403, 429):
                self.session = Session(False, message=_auth_message(e.detail) or str(e))
                return self.session
            raise
        self._save_cookies()
        self.session = self._session_from(_body(r))
        return self.session

    async def finish_verification(self, inquiry: str) -> Session:
        r = await self.request("POST", "/authentication/persona", params={"inquiry": inquiry})
        self._save_cookies()
        self.session = self._session_from(_body(r) or {})
        return self.session

    # -- simulations
    async def start_simulation(self, body: dict | list[dict]) -> str:
        """POST /simulations. Returns the simulation (or multi-simulation parent) URL path."""
        r = await self.request("POST", "/simulations", json_body=body)
        loc = r.headers.get("Location")
        if not loc:
            raise BrainError(f"Simulation accepted without a Location: {_body(r)}", r.status_code, _body(r))
        return urlsplit(loc).path

    async def wait_simulation(self, path: str) -> dict:
        return await self.poll(path, patience=4 * 3600)

    async def alpha(self, brain_id: str) -> dict:
        return await self.poll(f"/alphas/{brain_id}", patience=600)

    async def check(self, brain_id: str) -> dict:
        """Full submission check (self-correlation, prod-correlation…) — slow, async."""
        return await self.poll(f"/alphas/{brain_id}/check", patience=1800)

    async def correlations(self, brain_id: str, kind: str = "self") -> dict:
        return await self.poll(f"/alphas/{brain_id}/correlations/{kind}", patience=1800)

    async def pnl(self, brain_id: str) -> tuple[list[str], list[float]]:
        """Daily PnL (BRAIN returns cumulative; we difference it)."""
        body = await self.poll(f"/alphas/{brain_id}/recordsets/pnl", patience=600)
        props = [p.get("name") for p in (body.get("schema") or {}).get("properties", [])]
        rows = body.get("records") or []
        di = props.index("date") if "date" in props else 0
        pi = props.index("pnl") if "pnl" in props else 1
        dates = [row[di] for row in rows]
        cum = [float(row[pi] or 0) for row in rows]
        daily = [cum[0]] + [b - a for a, b in zip(cum, cum[1:])] if cum else []
        return dates, daily

    async def submit(self, brain_id: str) -> dict:
        """POST /alphas/{id}/submit, then poll until BRAIN has decided."""
        await self.request("POST", f"/alphas/{brain_id}/submit", ok=(201, 202, 200))
        try:
            return await self.poll(f"/alphas/{brain_id}/submit", patience=1800)
        except BrainError as e:
            # A 403 here carries the failed checks; surface them rather than crash.
            if e.status == 403:
                return e.body if isinstance(e.body, dict) else {"error": str(e)}
            raise

    async def set_properties(self, brain_id: str, **props: Any) -> dict:
        r = await self.request("PATCH", f"/alphas/{brain_id}", json_body=props)
        return _body(r)

    # -- catalog
    async def datasets(self, region: str, delay: int, universe: str) -> list[dict]:
        out, offset = [], 0
        while True:
            body = _body(await self.request("GET", "/data-sets", params={
                "instrumentType": "EQUITY", "region": region, "delay": delay, "universe": universe,
                "limit": 50, "offset": offset}))
            rows = body.get("results") or []
            out += rows
            offset += len(rows)
            if not rows or offset >= int(body.get("count") or 0):
                return out

    async def fields(self, dataset_id: str, region: str, delay: int, universe: str) -> list[dict]:
        out, offset = [], 0
        while True:
            body = _body(await self.request("GET", "/data-fields", params={
                "instrumentType": "EQUITY", "region": region, "delay": delay, "universe": universe,
                "dataset.id": dataset_id, "limit": 50, "offset": offset}))
            rows = body.get("results") or []
            out += rows
            offset += len(rows)
            if not rows or offset >= int(body.get("count") or 0) or offset >= 10_000:
                return out

    async def operators(self) -> list[dict]:
        return _body(await self.request("GET", "/operators")) or []

    # -- account progress
    async def pyramid_multipliers(self) -> list[dict]:
        b = _body(await self.request("GET", "/users/self/activities/pyramid-multipliers"))
        return b.get("pyramids") if isinstance(b, dict) else (b or [])

    async def pyramid_alphas(self, start: str | None = None, end: str | None = None) -> list[dict]:
        params = {k: v for k, v in {"startDate": start, "endDate": end}.items() if v}
        b = _body(await self.request("GET", "/users/self/activities/pyramid-alphas", params=params))
        return b.get("pyramids") if isinstance(b, dict) else (b or [])

    async def consultant_summary(self) -> dict:
        return _body(await self.request("GET", "/users/self/consultant/summary")) or {}

    async def my_alphas(self, status: str = "ACTIVE", limit: int = 100, offset: int = 0) -> dict:
        return _body(await self.request("GET", "/users/self/alphas", version="4.0", params={
            "limit": limit, "offset": offset, "status": status, "order": "-dateSubmitted"}))


def _body(r: httpx.Response) -> Any:
    if not r.content:
        return None
    try:
        return r.json()
    except ValueError:
        return r.text


_AUTH_MESSAGES = {
    "INVALID_CREDENTIALS": "Email or password is wrong.",
    "INVALID_CAPTCHA": "BRAIN rejected the captcha — try again.",
    "ACCOUNT_LOCKED": "Your BRAIN account is locked. Sign in on the BRAIN website first.",
    "TOO_MANY_ATTEMPTS": "Too many sign-in attempts. Wait a few minutes.",
}


def _auth_message(detail: str | None) -> str | None:
    if not detail:
        return None
    return _AUTH_MESSAGES.get(detail, detail)
