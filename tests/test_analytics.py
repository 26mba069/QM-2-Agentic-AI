"""Unit tests for analytics.py using in-memory synthetic data only.

Run:  .venv/Scripts/python.exe -m tests.test_analytics   (or with pytest, if installed)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analytics as an  # noqa: E402
from tests.synthetic import make_orders, to_csv_bytes  # noqa: E402


def prepared(n=2000, seed=7, **kw):
    raw = an.read_csv_bytes(to_csv_bytes(make_orders(n, seed, **kw)))
    return an.prepare(raw)


def close(a, b, tol=1e-6):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def test_reconciliation_and_kpis():
    df, rep = prepared()
    assert rep.rows_in == rep.rows_out == 2000
    assert rep.reconciliation["match_rate"] == 1.0
    k = an.kpis(df)
    assert close(k["profit"], df["profit_file"].sum())
    assert close(k["gross"] - k["discount"] - k["returned_sales"] - k["cogs"] - k["delivery"]
                 - k["return_handling"], k["profit"])
    assert close(k["margin"], k["profit"] / k["net_sales"])


def test_baseline_scenario_reproduces_actuals():
    df, _ = prepared()
    k = an.kpis(df)
    for sub in (df, df[df["campaign"] == "Evergreen"], df[df["category"] == "Toys"]):
        ks = an.kpis(sub)
        t = an.ScenarioModel(sub).evaluate(an.Levers())
        for key in ("profit", "net_sales", "gross", "cogs", "delivery", "return_handling", "returned_sales",
                    "margin", "return_rate", "late_rate"):
            assert close(t[key], ks[key]), (key, t[key], ks[key])
    assert close(an.ScenarioModel(df).evaluate(an.Levers())["profit"], k["profit"])


def test_lever_arithmetic():
    df, _ = prepared()
    m = an.ScenarioModel(df, asm=an.Assumptions(volume_loss_per_pp=0.0))
    base = m.evaluate(an.Levers())["profit"]
    ret = df["returned"]
    assert close(m.evaluate(an.Levers(product_cost_cut_pct=5))["profit"] - base, 0.05 * df["cogs"].sum())
    assert close(m.evaluate(an.Levers(delivery_cost_cut_pct=10))["profit"] - base, 0.10 * df["delivery_cost"].sum())
    assert close(m.evaluate(an.Levers(return_prevent_pct=100))["profit"] - base,
                 (df.loc[ret, "net_sales"] + df.loc[ret, "return_handling"]).sum())
    assert close(m.evaluate(an.Levers(salvage_pct=100))["profit"] - base, df.loc[ret, "cogs"].sum())
    cap = 30
    d0 = df["discount_pct"] / 100
    gain = (df["gross"] * (d0 - np.minimum(d0, cap / 100)) * (~ret)).sum()
    assert close(m.evaluate(an.Levers(discount_cap_pct=cap))["profit"] - base, gain, 1e-5)


def test_interactions_sum_exactly():
    df, _ = prepared()
    m = an.ScenarioModel(df)
    lev = an.Levers(discount_cap_pct=30, discount_cut_pp=3, return_prevent_pct=25, late_fix_pct=40,
                    product_cost_cut_pct=4, salvage_pct=20)
    comb, rows = m.standalone(lev)
    base = m.evaluate(an.Levers())["profit"]
    assert close(base + sum(r["Profit change"] for r in rows), comb["profit"])
    assert rows[-1]["lever"] == "interaction"


def test_scope_restricts_levers():
    df, _ = prepared()
    m = an.ScenarioModel(df, an.Scope(cost_categories=("Toys",)), an.Assumptions(volume_loss_per_pp=0))
    d = m.evaluate(an.Levers(product_cost_cut_pct=10))["profit"] - m.evaluate(an.Levers())["profit"]
    assert close(d, 0.1 * df.loc[df["category"] == "Toys", "cogs"].sum())
    m2 = an.ScenarioModel(df, an.Scope(cost_categories=()))
    assert close(m2.evaluate(an.Levers(product_cost_cut_pct=10))["profit"], m2.evaluate(an.Levers())["profit"])


def test_goal_seek_statuses():
    df, _ = prepared()
    m = an.ScenarioModel(df)
    base = m.evaluate(an.Levers())
    limits = {"discount_cap_pct": 20, "return_prevent_pct": 30, "product_cost_cut_pct": 5, "salvage_pct": 30}
    r = an.goal_seek(m, "margin", base["margin"] - 0.01, limits)
    assert r.status == "already_met"
    r = an.goal_seek(m, "margin", base["margin"] + 0.03, limits)
    assert r.status == "found", r.message
    assert r.plan_totals["margin"] >= base["margin"] + 0.03 - 1e-9
    for k, v in an.asdict(r.plan).items():
        if k == "discount_cap_pct":
            assert v >= limits[k] - 1e-9
        elif k in limits:
            assert v <= limits[k] + 1e-9
    r = an.goal_seek(m, "profit", base["profit"] * 1.1, limits)
    assert r.status == "found" and r.plan_totals["profit"] >= base["profit"] * 1.1 - 1e-6
    r = an.goal_seek(m, "margin", 0.95, limits)
    assert r.status == "proven_unattainable", r.status
    r = an.goal_seek(m, "margin", 1.5, limits)
    assert r.status == "invalid"
    r = an.goal_seek(m, "profit", base["profit"] * 1.5, {"delivery_cost_cut_pct": 0.0})
    assert r.status == "proven_unattainable"


def test_upper_bound_is_valid():
    """The bound must never be below what any feasible plan achieves (property test)."""
    df, _ = prepared(800, seed=3)
    rng = np.random.default_rng(0)
    for vol in (0.0, 1.0, 3.0):
        m = an.ScenarioModel(df, asm=an.Assumptions(volume_loss_per_pp=vol))
        limits = {"discount_cap_pct": 15, "discount_cut_pp": 10, "return_prevent_pct": 40, "late_fix_pct": 60,
                  "product_cost_cut_pct": 8, "delivery_cost_cut_pct": 20, "salvage_pct": 50}
        for kind, tgt in (("profit", 0.0), ("margin", 0.2)):
            bound = m.upper_bound(limits, kind, tgt)
            for _ in range(150):
                lev = an.Levers(discount_cap_pct=rng.uniform(15, 100), discount_cut_pp=rng.uniform(0, 10),
                                return_prevent_pct=rng.uniform(0, 40), late_fix_pct=rng.uniform(0, 60),
                                product_cost_cut_pct=rng.uniform(0, 8), delivery_cost_cut_pct=rng.uniform(0, 20),
                                salvage_pct=rng.uniform(0, 50))
                t = m.evaluate(lev)
                val = t["profit"] - (tgt if kind == "profit" else tgt * t["net_sales"])
                assert val <= bound + 1e-6 * max(1, abs(bound)), (vol, kind, val, bound)


def test_insights_are_data_driven():
    df, _ = prepared()
    text = " ".join(i["title"] + " " + i["body"] for i in an.generate_insights(df))
    assert "Clearance Blitz" in text
    for real_label in ("MegaFest", "Bengaluru", "Smartwatch", "Fashion"):
        assert real_label not in text
    df2, _ = prepared(loss_campaign="Mega Markdown")
    text2 = " ".join(i["body"] for i in an.generate_insights(df2))
    assert "Mega Markdown" in text2 and "Clearance Blitz" not in text2


def test_validation_errors():
    good = make_orders(50)
    cases = {
        "empty": b"",
        "header only": to_csv_bytes(good.head(0)),
        "binary": b"\x89PNG\r\n\x1a\n\x00\x00\x00binary",
        "missing column": to_csv_bytes(good.drop(columns=["Unit_Cost_INR"])),
        "not a table": b"hello world\njust some text\n",
    }
    for name, data in cases.items():
        try:
            an.prepare(an.read_csv_bytes(data))
        except an.DataError as e:
            if name == "missing column":
                assert "Unit_Cost_INR" in str(e)
        else:
            raise AssertionError(f"{name} should fail")


def test_flexible_input_and_cleaning():
    df = make_orders(300)
    df.columns = [c.lower().replace("_", " ") for c in df.columns]  # renamed headers
    df.loc[0:4, "city"] = "  alpha city "  # inconsistent label
    df["units"] = df["units"].astype(object)
    df.loc[5, "units"] = "abc"  # invalid core value
    df.loc[6, "customer rating"] = 9  # out of range
    df = pd.concat([df, df.iloc[[10]]])  # duplicate row
    out, rep = an.prepare(an.read_csv_bytes(to_csv_bytes(df, sep=";")))
    assert len(out) == 299  # duplicate and invalid row removed
    assert set(out["city"]) <= {"Alpha City", "Beta Town", "Gamma Port"}
    issues = " ".join(i["Issue"] for i in rep.issues)
    assert "duplicate" in issues.lower() and "Customer_Rating outside" in issues


def test_city_synonyms_only_when_both_present():
    df = make_orders(100)
    df.loc[:9, "City"] = "Bombay"
    out, _ = an.prepare(an.read_csv_bytes(to_csv_bytes(df)))
    assert "Bombay" in set(out["city"])  # no 'Mumbai' present -> untouched
    df.loc[10:19, "City"] = "Mumbai"
    out, _ = an.prepare(an.read_csv_bytes(to_csv_bytes(df)))
    assert "Bombay" not in set(out["city"])
    out, _ = an.prepare(an.read_csv_bytes(to_csv_bytes(df)), merge_city_synonyms=False)
    assert "Bombay" in set(out["city"])


def test_original_input_not_modified():
    raw = an.read_csv_bytes(to_csv_bytes(make_orders(100)))
    before = raw.copy()
    an.prepare(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_minimal_required_columns_only():
    df = make_orders(200)[["Units", "Gross_Sales_INR", "Net_Sales_INR", "Unit_Cost_INR", "Delivery_Cost_INR",
                           "Returned"]]
    out, rep = an.prepare(an.read_csv_bytes(to_csv_bytes(df)))
    assert len(out) == 200 and an.generate_insights(out)
    m = an.ScenarioModel(out)
    assert close(m.evaluate(an.Levers())["profit"], an.kpis(out)["profit"])
    assert an.goal_seek(m, "margin", 0.99, {"product_cost_cut_pct": 5}).status == "proven_unattainable"


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"{'ALL PASSED' if not fails else f'{fails} FAILED'}")
    sys.exit(1 if fails else 0)
