import pytest
from alphaforge import fx


def test_roundtrip_and_summary():
    src = "a = ts_backfill(est_eps, 21);\nb = group_rank(ts_rank(a / cap, 126), subindustry);\n-b"
    c = fx.canonical(src)
    assert fx.canonical(c) == c
    s = fx.summarize(src)
    assert s.fields == ["est_eps", "cap"] and s.groups == ["subindustry"]
    assert "ts_backfill" in s.operators


def test_precedence_and_ternary():
    assert fx.canonical("(a + b) * c") == "(a + b) * c"
    assert fx.canonical("a - (b - c)") == "a - (b - c)"
    assert fx.canonical("rank(x) > 0.5 ? 1 : -1") == "rank(x) > 0.5 ? 1 : -1"
    assert fx.canonical("winsorize(x, std=4)") == "winsorize(x, std=4)"
    assert fx.canonical('bucket(rank(adv20), range="0.1,1,0.1")') == 'bucket(rank(adv20), range="0.1,1,0.1")'


def test_rewrites():
    assert fx.wrap("a = rank(x); a * 2", "ts_mean({x}, 5)") == "a = rank(x); ts_mean(a * 2, 5)"
    assert fx.negate("-rank(x)") == "rank(x)"
    assert fx.swap_field("rank(foo) + foo", "foo", "bar") == "rank(bar) + bar"
    assert fx.replace_call("scale(ts_mean(x, 5))", "scale", "rank") == "rank(ts_mean(x, 5))"
    assert fx.scale_windows("ts_mean(ts_backfill(x, 21), 63)", 2) == "ts_mean(ts_backfill(x, 21), 126)"


def test_fingerprint_ignores_formatting():
    s = {"region": "USA", "universe": "TOP3000", "delay": 1, "decay": 0}
    assert fx.fingerprint("rank( x )", s) == fx.fingerprint("rank(x)", s)
    assert fx.fingerprint("rank(x)", s) != fx.fingerprint("rank(x)", {**s, "decay": 4})


@pytest.mark.parametrize("bad", ["rank(x", "rank(x,)", "", "a = ;"])
def test_errors(bad):
    with pytest.raises(fx.FxError):
        fx.parse(bad)
