"""A small in-memory imitation of the BRAIN API, enough to drive the whole engine in tests."""

import base64
import hashlib
import itertools
import json

import httpx

SALT, NUMBER = "s4lt", 4242


class FakeBrain:
    def __init__(self, multi=True, passing=lambda expr: "group_rank" in expr):
        self.multi = multi
        self.passing = passing
        self.signed_in = False
        self.sims: dict[str, dict] = {}
        self.alphas: dict[str, dict] = {}
        self.polls: dict[str, int] = {}
        self.submitted: list[str] = []
        self.patches: list[tuple[str, dict]] = []
        self.ids = itertools.count(1)

    def transport(self):
        return httpx.MockTransport(self.handle)

    def _alpha(self, expr, settings):
        aid = f"A{next(self.ids)}"
        good = self.passing(expr)
        sharpe = 1.9 if good else 0.4
        checks = [
            {"name": "LOW_SHARPE", "result": "PASS" if good else "FAIL", "limit": 1.58, "value": sharpe},
            {"name": "LOW_FITNESS", "result": "PASS" if good else "FAIL", "limit": 1.0, "value": 1.3 if good else 0.2},
            {"name": "HIGH_TURNOVER", "result": "PASS", "limit": 0.7, "value": 0.2},
            {"name": "SELF_CORRELATION", "result": "PENDING"},
            {"name": "MATCHES_PYRAMID", "result": "PASS", "pyramids": [{"name": f"{settings['region']}/D1/MODEL", "multiplier": 1.3}]},
        ]
        self.alphas[aid] = {"id": aid, "status": "UNSUBMITTED", "settings": settings, "regular": {"code": expr},
                            "is": {"sharpe": sharpe, "fitness": 1.3 if good else 0.2, "turnover": 0.2, "returns": 0.08,
                                   "drawdown": 0.05, "margin": 0.0008, "checks": checks},
                            "train": {"sharpe": sharpe}, "test": {"sharpe": sharpe * 0.9}}
        return aid

    def handle(self, req: httpx.Request) -> httpx.Response:
        p, m = req.url.path, req.method
        if p == "/authentication" and m == "GET":
            return httpx.Response(200, json={"user": {"id": "XY1234"}, "permissions": ["MULTI_SIMULATION"] if self.multi else [], "token": {"expiry": 14400}}) if self.signed_in else httpx.Response(401, json={"detail": "Incorrect authentication credentials."})
        if p == "/captcha":
            ch = hashlib.sha256(f"{SALT}{NUMBER}".encode()).hexdigest()
            return httpx.Response(200, json={"algorithm": "SHA-256", "challenge": ch, "salt": SALT, "signature": "sig", "maxnumber": 100000})
        if p == "/authentication" and m == "POST":
            cap = json.loads(base64.b64decode(json.loads(req.content)["captcha"]))
            assert cap["number"] == NUMBER and req.headers.get("authorization", "").startswith("Basic ")
            self.signed_in = True
            return httpx.Response(201, json={"user": {"id": "XY1234"}, "permissions": ["MULTI_SIMULATION"] if self.multi else [], "token": {"expiry": 14400}}, headers={"set-cookie": "t=abc; Path=/"})
        if not self.signed_in:
            return httpx.Response(401, json={"detail": "not signed in"})
        if p == "/simulations" and m == "POST":
            body = json.loads(req.content)
            sid = f"S{next(self.ids)}"
            if isinstance(body, list):
                assert len({(b["settings"]["region"], b["settings"]["delay"]) for b in body}) == 1, "multi-sim mixes markets"
                kids = []
                for b in body:
                    cid = f"S{next(self.ids)}"
                    self.sims[cid] = {"alpha": self._alpha(b["regular"], b["settings"]), "status": "COMPLETE"}
                    kids.append(cid)
                self.sims[sid] = {"children": kids, "status": "COMPLETE"}
            else:
                self.sims[sid] = {"alpha": self._alpha(body["regular"], body["settings"]), "status": "COMPLETE"}
            return httpx.Response(201, headers={"Location": f"https://api.worldquantbrain.com/simulations/{sid}"})
        if p.startswith("/simulations/"):
            sid = p.rsplit("/", 1)[1]
            self.polls[sid] = self.polls.get(sid, 0) + 1
            if self.polls[sid] == 1:
                return httpx.Response(200, json={"progress": 0.5}, headers={"Retry-After": "0.01"})
            return httpx.Response(200, json=self.sims[sid])
        if p.startswith("/alphas/"):
            parts = p.split("/")
            aid = parts[2]
            a = self.alphas[aid]
            if len(parts) == 3 and m == "GET":
                return httpx.Response(200, json=a)
            if len(parts) == 3 and m == "PATCH":
                self.patches.append((aid, json.loads(req.content)))
                return httpx.Response(200, json=a)
            if parts[3] == "recordsets":
                recs = [[f"2020-01-{d:02d}", float(d * (7 if a['is']['sharpe'] > 1 else -3) % 11)] for d in range(1, 29)] * 10
                recs = [[f"20{10 + i // 250:02d}-{(i // 21) % 12 + 1:02d}-{i % 21 + 1:02d}", float((i * 37 + len(aid) * 11) % 101)] for i in range(300)]
                return httpx.Response(200, json={"schema": {"properties": [{"name": "date"}, {"name": "pnl"}]}, "records": recs})
            if parts[3] == "check":
                checks = [c if c["name"] != "SELF_CORRELATION" else {"name": "SELF_CORRELATION", "result": "PASS", "limit": 0.7, "value": 0.31} for c in a["is"]["checks"]]
                return httpx.Response(200, json={"is": {"checks": checks}})
            if parts[3] == "submit":
                if m == "POST":
                    self.submitted.append(aid)
                    a["status"] = "ACTIVE"
                    return httpx.Response(201)
                return httpx.Response(200, json={"is": {"checks": a["is"]["checks"]}})
        if p.endswith("pyramid-multipliers"):
            return httpx.Response(200, json={"pyramids": [{"region": "USA", "delay": 1, "category": {"id": "model", "name": "Model"}, "multiplier": 1.3}]})
        if p.endswith("pyramid-alphas"):
            return httpx.Response(200, json={"pyramids": [{"region": "USA", "delay": 1, "category": {"id": "model", "name": "Model"}, "alphaCount": 1}]})
        if p.endswith("consultant/summary"):
            return httpx.Response(200, json={"quarters": [{"name": "2026-Q4", "startDate": "2026-10-01", "endDate": "2026-12-31"}]})
        if p == "/users/self/alphas":
            return httpx.Response(200, json={"count": 0, "results": []})
        return httpx.Response(404, json={"detail": f"fake has no {m} {p}"})
