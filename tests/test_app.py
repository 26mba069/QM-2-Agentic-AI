"""End-to-end tests of app.py with Streamlit's AppTest (headless), using in-memory data.

Run:  .venv/Scripts/python.exe -m tests.test_app
"""
from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import analytics as an  # noqa: E402
from tests.synthetic import make_orders, to_csv_bytes  # noqa: E402

APP = str(ROOT / "app.py")


def new_app():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    return at


def texts(at):
    out = []
    for coll in (at.title, at.markdown, at.caption, at.info, at.warning, at.error, at.success, at.subheader):
        out += [str(e.value) for e in coll]
    return "\n".join(out)


def upload(at, data: bytes, name="orders.csv"):
    at.file_uploader(key="uploader").set_value((name, data, "text/csv"))
    at.run()
    return at


def metric(at, label, nth=0):
    ms = [m for m in at.metric if m.label == label]
    return ms[nth]


def no_exceptions(at):
    assert not at.exception, [e.value for e in at.exception]


def test_landing_page_without_upload():
    at = new_app()
    no_exceptions(at)
    t = texts(at)
    assert "upload your order data" in t.lower()
    assert "do not upload confidential or personal data" in t.lower()
    assert not at.metric  # nothing analysed without data


def test_upload_any_filename_and_kpis_match():
    df = make_orders(2000, seed=11)
    at = upload(new_app(), to_csv_bytes(df), name="Q3 export (final) v2.csv")
    no_exceptions(at)
    prep, _ = an.prepare(an.read_csv_bytes(to_csv_bytes(df)))
    k = an.kpis(prep)
    assert metric(at, "Orders").value == f"{k['orders']:,}"
    assert metric(at, "Contribution profit").value == an.inr(k["profit"])
    assert metric(at, "Profit margin").value == an.pct(k["margin"])
    assert "Management Insights" in texts(at)
    assert len(at.tabs) == 7


def test_invalid_files_show_meaningful_errors():
    at = new_app()
    upload(at, to_csv_bytes(make_orders(50).drop(columns=["Net_Sales_INR"])), "bad.csv")
    no_exceptions(at)
    err = " ".join(e.value for e in at.error)
    assert "missing required column" in err and "Net_Sales_INR" in err
    upload(at, b"\x00\x01\x02 binary junk", "fake.csv")
    no_exceptions(at)
    assert "binary" in " ".join(e.value for e in at.error)
    upload(at, b"", "empty.csv")
    no_exceptions(at)
    assert at.error


def test_replace_and_remove_upload_clears_state():
    at = upload(new_app(), to_csv_bytes(make_orders(1000, seed=1)), "a.csv")
    at.multiselect(key="f_campaign").set_value(["Evergreen"]).run()
    assert "Filters:" in texts(at)
    at.slider(key="s_cost").set_value(5.0).run()
    upload(at, to_csv_bytes(make_orders(600, seed=2, loss_campaign="Deep Deal")), "b.csv")
    no_exceptions(at)
    assert at.multiselect(key="f_campaign").value == []
    assert at.slider(key="s_cost").value == 0.0
    assert metric(at, "Orders").value == "600"
    assert "Deep Deal" in texts(at) and "Clearance Blitz" not in texts(at)
    at.file_uploader(key="uploader").set_value(None)
    at.run()
    no_exceptions(at)
    assert "df" not in at.session_state and "data_sig" not in at.session_state
    assert not at.metric


def test_filters_and_empty_result():
    df = make_orders(1500, seed=4)
    at = upload(new_app(), to_csv_bytes(df))
    at.multiselect(key="f_campaign").set_value(["Evergreen"]).run()
    no_exceptions(at)
    n = int((df["Campaign"] == "Evergreen").sum())
    assert f"Analysing **{n:,}** of 1,500" in texts(at)
    assert metric(at, "Orders").value == f"{n:,}"
    at.slider(key="f_disc").set_value((40.0, 50.0)).run()  # Evergreen discounts are 0-10%
    no_exceptions(at)
    assert "No orders match the selected filters" in texts(at)
    at.button[[b.label for b in at.button].index("Reset filters")].click().run()
    no_exceptions(at)
    assert metric(at, "Orders").value == "1,500"


def test_scenario_baseline_and_change():
    df = make_orders(1500, seed=5)
    at = upload(new_app(), to_csv_bytes(df))
    assert "scenario equals the actual" in texts(at)
    prep, _ = an.prepare(an.read_csv_bytes(to_csv_bytes(df)))
    k = an.kpis(prep)
    # second 'Contribution profit' metric is the What-if one
    assert metric(at, "Contribution profit", 1).value == an.inr(k["profit"])
    at.slider(key="s_cost").set_value(5.0).run()
    no_exceptions(at)
    assert metric(at, "Contribution profit", 1).value == an.inr(k["profit"] + 0.05 * k["cogs"])
    assert "scenario equals the actual" not in texts(at)
    # invalid/edge input: zero volume-loss and a full cap
    at.number_input(key="s_vol").set_value(0.0).run()
    at.slider(key="s_cap").set_value(0.0).run()
    no_exceptions(at)
    at.button[[b.label for b in at.button].index("↺ Reset scenario to today")].click().run()
    no_exceptions(at)
    assert metric(at, "Contribution profit", 1).value == an.inr(k["profit"])


def test_goal_seek_and_load_plan():
    at = upload(new_app(), to_csv_bytes(make_orders(1500, seed=6)))
    labels = [b.label for b in at.button]
    at.button[labels.index("🎯 Find a plan")].click().run()
    no_exceptions(at)
    assert any("Target" in s.value for s in at.success)
    labels = [b.label for b in at.button]
    at.button[labels.index("Load this plan into the What-if tab")].click().run()
    no_exceptions(at)
    moved = [at.slider(key=k).value for k in ("s_cap", "s_cut", "s_ret", "s_late", "s_cost", "s_deliv", "s_salv")]
    assert moved != [100.0, 0, 0, 0, 0, 0, 0]
    # unreachable target -> proven
    at.number_input(key="gs_tm").set_value(95.0).run()
    at.button[[b.label for b in at.button].index("🎯 Find a plan")].click().run()
    no_exceptions(at)
    assert any("proven" in e.value for e in at.error)


def test_sessions_are_isolated():
    a, b = new_app(), new_app()
    upload(a, to_csv_bytes(make_orders(900, seed=8)), "a.csv")
    upload(b, to_csv_bytes(make_orders(400, seed=9, loss_campaign="Only In B")), "b.csv")
    a.run()
    assert metric(a, "Orders").value == "900" and metric(b, "Orders").value == "400"
    assert "Only In B" not in texts(a) and "Only In B" in texts(b)
    c = new_app()  # a fresh session sees no data
    assert not c.metric and "df" not in c.session_state


def test_constellation_switching():
    df = make_orders(1200, seed=12)
    at = upload(new_app(), to_csv_bytes(df))
    no_exceptions(at)
    assert at.session_state["gal_dim"] in ("campaign", "category", "product", "channel", "city", "discount_band",
                                           "delay_band")
    for dim in ("category", "product", "city"):
        at.session_state["gal_dim"] = dim
        at.run()
        no_exceptions(at)
        seg = at.selectbox(key="gal_seg").value
        assert seg in set(df[{"category": "Category", "product": "Product", "city": "City"}[dim]])
    at.selectbox(key="gal_seg").set_value("Gamma Port").run()
    no_exceptions(at)
    assert "Gamma Port" in texts(at)


def test_minimal_columns_dataset():
    df = make_orders(300)[["Units", "Gross_Sales_INR", "Net_Sales_INR", "Unit_Cost_INR", "Delivery_Cost_INR",
                           "Returned"]]
    at = upload(new_app(), to_csv_bytes(df), "minimal.csv")
    no_exceptions(at)
    assert metric(at, "Orders").value == "300"


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}", flush=True)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}", flush=True)
    print("ALL PASSED" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)
