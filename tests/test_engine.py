import asyncio
import random

import pytest

from alphaforge import gen, results
from alphaforge.brain import Brain, solve_altcha
from alphaforge.engine import Engine
from alphaforge.store import Store
from fakebrain import FakeBrain, SALT, NUMBER
import hashlib


def test_altcha():
    ch = {"algorithm": "SHA-256", "challenge": hashlib.sha256(f"{SALT}{NUMBER}".encode()).hexdigest(), "salt": SALT}
    import base64, json
    assert json.loads(base64.b64decode(solve_altcha(ch)))["number"] == NUMBER


def test_diagnosis():
    near = {"sharpe": 1.7, "fitness": 0.7, "turnover": 0.8, "failed": ["LOW_FITNESS", "HIGH_TURNOVER"],
            "checks": [{"name": "LOW_SHARPE", "limit": 1.58}]}
    assert results.diagnose(near).kind == "NEAR_TURNOVER"
    assert results.diagnose({**near, "sharpe": -1.9}).kind == "FLIP"
    row = {"id": 1, "expr": "scale(ts_backfill(f, 21))", "settings": {}, "region": "USA", "delay": 1,
           "universe": "TOP3000", **near}
    recipes = [c.recipe for c in gen.repairs_for(row)]
    assert any("decay" in r for r in recipes) and any("hump" in r for r in recipes)


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "t.db")
    with s.tx() as c:
        c.execute("INSERT INTO datasets VALUES ('model1','USA',1,'TOP3000','Model data','Model',NULL,'',0.9,3,2,5,5)")
        for i in range(2):
            c.execute("INSERT INTO fields VALUES (?, 'USA',1,'TOP3000','model1','Model','MATRIX','a model field',0.9,1,1)", (f"mfield{i}",))
    return s


async def _drive(store, fake, rounds=60):
    brain = Brain(store, transport=fake.transport())
    eng = Engine(store, brain)
    s = await brain.sign_in("me@example.com", "pw")
    assert s.signed_in and s.can_multi == fake.multi
    await eng.start()
    assert eng.status.signed_in
    queued = await eng.plan(20)
    assert queued > 0
    for _ in range(rounds):
        await asyncio.sleep(0.2)
        left = store.scalar("SELECT count(*) FROM alphas WHERE state IN ('queued','running')")
        if left == 0:
            break
    await eng.stop()
    return eng, brain


@pytest.mark.parametrize("multi", [True, False])
async def test_end_to_end(store, multi):
    fake = FakeBrain(multi=multi)
    eng, brain = await _drive(store, fake)
    done = store.scalar("SELECT count(*) FROM alphas WHERE state='done'")
    errors = store.q("SELECT error FROM alphas WHERE state='error'")
    assert done > 0 and not errors, [e[0] for e in errors]
    passing = store.q("SELECT * FROM alphas WHERE passes=1")
    assert passing, "the fake passes group_rank ideas"
    # vetting: pnl + BRAIN check → ready
    from alphaforge.store import decode
    r = decode(passing[0])
    await eng.vet(r)
    assert store.alpha(r["id"])["note"] == "ready"
    short = eng.shortlist()
    assert short and short[0]["ready"]
    out = await eng.submit(short[0]["id"], description="Idea: x\nRationale for data used: y\nRationale for operators used: z")
    assert out["ok"], out
    assert store.alpha(short[0]["id"])["status"] == "ACTIVE"
    assert fake.patches and fake.patches[0][1] == {"regular": {"description": "Idea: x\nRationale for data used: y\nRationale for operators used: z"}}
    await eng.sync_account()
    pyr = store.get("brain.pyramids")
    assert pyr["counts"] == {"USA/D1/MODEL": 1} and pyr["multipliers"] == {"USA/D1/MODEL": 1.3}
    await brain.close()


async def test_budget_stops_runner(store):
    store.put("config", {"daily_budget": 3})
    fake = FakeBrain(multi=True)
    eng, brain = await _drive(store, fake, rounds=15)
    assert store.scalar("SELECT count(*) FROM alphas WHERE started_at IS NOT NULL") == 3
    await brain.close()
