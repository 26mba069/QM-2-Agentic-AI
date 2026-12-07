"""Analytics core for the profitability decision-support app.

Everything here is pure computation on in-memory pandas/NumPy objects:
no Streamlit, no disk I/O, no network, no logging of data. All results are
derived from the dataset passed in; nothing about particular cities,
products, campaigns, dates or row counts is hard-coded.
"""
from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import asdict, dataclass, field, replace

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------

# canonical internal name -> (expected CSV column, description, required)
SCHEMA: dict[str, tuple[str, str, bool]] = {
    "order_id": ("Order_ID", "Unique order identifier", False),
    "order_date": ("Order_Date", "Order date (YYYY-MM-DD)", False),
    "order_hour": ("Order_Hour", "Hour of day the order was placed (0-23)", False),
    "city": ("City", "Customer city", False),
    "category": ("Category", "Product category", False),
    "product": ("Product", "Product name", False),
    "channel": ("Sales_Channel", "Sales channel (e.g. app, website)", False),
    "campaign": ("Campaign", "Marketing campaign the order belongs to", False),
    "units": ("Units", "Units in the order", True),
    "list_price": ("List_Price_INR", "List price per unit", False),
    "discount_pct_file": ("Discount_Pct", "Discount percentage as recorded", False),
    "gross": ("Gross_Sales_INR", "Units x list price, before discount", True),
    "net_sales": ("Net_Sales_INR", "Order value after discount, before returns", True),
    "unit_cost": ("Unit_Cost_INR", "Product cost per unit", True),
    "delivery_cost": ("Delivery_Cost_INR", "Outbound delivery cost of the order", True),
    "return_handling": ("Return_Handling_Cost_INR", "Reverse-logistics cost when returned", False),
    "distance_km": ("Delivery_Distance_km", "Delivery distance", False),
    "promised_hours": ("Promised_Delivery_Hours", "Promised delivery time (hours)", False),
    "actual_hours": ("Actual_Delivery_Hours", "Actual delivery time (hours)", False),
    "returned": ("Returned", "Whether the order was returned (Yes/No)", True),
    "return_reason": ("Return_Reason", "Reason for return", False),
    "rating": ("Customer_Rating", "Customer rating (1-5)", False),
    "profit_file": ("Contribution_Profit_INR", "Profit as recorded in the file (used only to reconcile)", False),
}
REQUIRED = [k for k, v in SCHEMA.items() if v[2]]
CATEGORICAL = ["city", "category", "product", "channel", "campaign"]
NUMERIC = ["order_hour", "units", "list_price", "discount_pct_file", "gross", "net_sales", "unit_cost",
           "delivery_cost", "return_handling", "distance_km", "promised_hours", "actual_hours", "rating",
           "profit_file"]

# Well-known alternative spellings of Indian city names. Applied only when
# BOTH spellings occur in the uploaded data (i.e. a genuine duplicate label),
# reported in the data-quality log, and can be switched off in the app.
CITY_SYNONYMS = {
    "bangalore": "bengaluru", "bombay": "mumbai", "madras": "chennai", "calcutta": "kolkata",
    "gurgaon": "gurugram", "poona": "pune", "trivandrum": "thiruvananthapuram",
    "baroda": "vadodara", "mysore": "mysuru", "cochin": "kochi", "benares": "varanasi",
}

DIMENSIONS = {
    "campaign": "Campaign",
    "category": "Category",
    "product": "Product",
    "channel": "Sales channel",
    "city": "City",
    "discount_band": "Discount band",
    "delivery_status": "Delivery status",
    "delay_band": "Delivery delay",
    "return_reason": "Return reason",
    "units_band": "Units per order",
    "daypart": "Time of day",
    "distance_band": "Delivery distance",
}

DISCOUNT_EDGES = [0, 10, 20, 30, 40, 50]
YES = {"yes", "y", "true", "t", "1", "returned", "1.0"}
NO = {"no", "n", "false", "f", "0", "not returned", "0.0"}


class DataError(Exception):
    """Raised with a user-facing message when the upload cannot be analysed."""


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


# --------------------------------------------------------------------------
# Reading and validation
# --------------------------------------------------------------------------

def read_csv_bytes(data: bytes) -> pd.DataFrame:
    """Parse uploaded bytes into a DataFrame (in memory only)."""
    if data is None or len(data.strip()) == 0:
        raise DataError("The uploaded file is empty.")
    if b"\x00" in data[:4096]:
        raise DataError("The file does not look like a text CSV file (it contains binary data). "
                        "Please export the data as CSV (comma-separated values) and upload again.")
    text = None
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    try:
        df = pd.read_csv(io.StringIO(text), low_memory=False)
        if df.shape[1] == 1:  # maybe a different delimiter
            df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
    except pd.errors.EmptyDataError:
        raise DataError("The file contains no data.") from None
    except (pd.errors.ParserError, ValueError, csv.Error) as exc:
        raise DataError(f"The file could not be read as a CSV table ({type(exc).__name__}). "
                        "Check that it is a valid comma-separated file.") from None
    if df.empty:
        raise DataError("The file has column headers but no data rows.")
    return df


def map_columns(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Match CSV headers to the schema (case, spaces and punctuation ignored)."""
    lookup: dict[str, list[str]] = {}
    for col in raw.columns:
        lookup.setdefault(_norm(col), []).append(col)
    rename, notes = {}, []
    for key, (expected, _, _) in SCHEMA.items():
        hits = lookup.get(_norm(expected), [])
        if len(hits) > 1:
            raise DataError(f"The file has more than one column matching '{expected}': {hits}. "
                            "Please keep only one.")
        if hits:
            rename[hits[0]] = key
            if hits[0] != expected:
                notes.append(f"Column '{hits[0]}' interpreted as '{expected}'.")
    missing = [SCHEMA[k][0] for k in REQUIRED if k not in rename.values()]
    if missing:
        raise DataError(
            "The file is missing required column(s): " + ", ".join(missing) + ". "
            "Required columns are: " + ", ".join(SCHEMA[k][0] for k in REQUIRED) + ".")
    df = raw[list(rename)].rename(columns=rename)
    ignored = [c for c in raw.columns if c not in rename]
    if ignored:
        notes.append(f"{len(ignored)} unrecognised column(s) ignored: {', '.join(map(str, ignored[:10]))}"
                     + ("..." if len(ignored) > 10 else ""))
    return df, notes


def _to_num(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.astype(float)
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    cleaned = s.astype("string").str.replace(r"(?i)[,\s₹]|inr|rs\.?", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce").astype(float)


def _clean_text(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    return s.mask(s == "")


def _harmonise(s: pd.Series, synonyms: dict[str, str] | None = None) -> tuple[pd.Series, list[tuple[str, str, int]]]:
    """Merge labels differing only in case/spacing/punctuation (and optional synonyms).

    Returns the harmonised series and a list of (label, merged_into, rows)."""
    merges = []
    vc = s.value_counts()
    key = {lab: re.sub(r"[\W_]+", "", lab.casefold()) for lab in vc.index}
    present_keys = set(key.values())
    if synonyms:
        for lab, k in list(key.items()):
            target = synonyms.get(k)
            if target and target in present_keys:
                key[lab] = target
    groups: dict[str, list[str]] = {}
    for lab in vc.index:  # vc is sorted by frequency, so first = most common
        groups.setdefault(key[lab], []).append(lab)
    mapping = {}
    for gkey, labs in groups.items():
        if len(labs) > 1:
            # canonical label: the preferred (synonym target) spelling if present,
            # otherwise the most frequent spelling within the group
            own = [lab for lab in labs if re.sub(r"[\W_]+", "", lab.casefold()) == gkey]
            canon = own[0] if own else labs[0]
            labs = [canon] + [lab for lab in labs if lab != canon]
            for lab in labs[1:]:
                mapping[lab] = canon
                merges.append((lab, canon, int(vc[lab])))
    return (s.replace(mapping) if mapping else s), merges


@dataclass
class QualityReport:
    rows_in: int = 0
    rows_out: int = 0
    issues: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    reconciliation: dict | None = None

    def add(self, issue: str, rows: int, action: str):
        if rows:
            self.issues.append({"Issue": issue, "Rows affected": int(rows), "Action taken": action})


def prepare(raw: pd.DataFrame, merge_city_synonyms: bool = True) -> tuple[pd.DataFrame, QualityReport]:
    """Validate, clean and enrich an uploaded order table. Never mutates `raw`."""
    df, notes = map_columns(raw)
    df = df.copy()
    rep = QualityReport(rows_in=len(df), notes=notes)

    # text columns
    for c in CATEGORICAL + ["return_reason", "order_id"]:
        if c in df:
            df[c] = _clean_text(df[c])
    for c in CATEGORICAL:
        if c in df:
            merged, merges = _harmonise(df[c], CITY_SYNONYMS if (c == "city" and merge_city_synonyms) else None)
            df[c] = merged
            for lab, canon, cnt in merges:
                rep.add(f"Inconsistent {SCHEMA[c][0]} label '{lab}'", cnt, f"Merged into '{canon}'")
            n_missing = int(df[c].isna().sum())
            rep.add(f"Missing {SCHEMA[c][0]}", n_missing, "Labelled 'Unknown'")
            # categorical dtype: identical values/labels, much faster grouping
            df[c] = df[c].fillna("Unknown").astype(str).astype("category")

    # numerics
    for c in NUMERIC:
        if c in df:
            before = df[c].notna()
            df[c] = _to_num(df[c])
            bad = int((before & df[c].isna()).sum())
            rep.add(f"Non-numeric values in {SCHEMA[c][0]}", bad, "Treated as missing")

    # returned flag
    r = df["returned"]
    if pd.api.types.is_bool_dtype(r):
        flag = r.astype("boolean")
    else:
        t = r.astype("string").str.strip().str.lower()
        flag = pd.Series(pd.NA, index=df.index, dtype="boolean")
        flag[t.isin(YES).fillna(False).to_numpy(bool)] = True
        flag[t.isin(NO).fillna(False).to_numpy(bool)] = False
    df["returned"] = flag

    # exact duplicates
    dups = df.duplicated()
    rep.add("Exact duplicate rows", int(dups.sum()), "Removed (kept first occurrence)")
    df = df[~dups]
    if "order_id" in df:
        dup_ids = df["order_id"].notna() & df["order_id"].duplicated(keep=False)
        rep.add("Order_ID used by more than one (non-identical) row", int(dup_ids.sum()),
                "Kept; treated as separate order lines")

    # invalid core rows
    core = ["units", "gross", "net_sales", "unit_cost", "delivery_cost"]
    invalid = df[core].isna().any(axis=1) | df["returned"].isna()
    rep.add("Missing/invalid core value (units, sales, cost or returned flag)", int(invalid.sum()),
            "Excluded from analysis")
    df = df[~invalid]
    neg = (df["units"] <= 0) | (df["gross"] <= 0) | (df["net_sales"] < 0) | (df["unit_cost"] < 0) | (
        df["delivery_cost"] < 0)
    rep.add("Zero/negative units or gross sales, or negative sales/costs", int(neg.sum()), "Excluded from analysis")
    df = df[~neg]
    over = df["net_sales"] > df["gross"] * 1.001 + 0.01
    rep.add("Net sales greater than gross sales (negative discount)", int(over.sum()), "Excluded from analysis")
    df = df[~over]

    if df.empty:
        raise DataError("No valid rows remain after validation. Check that the sales, cost, units "
                        "and Returned columns contain valid values.")

    df = df.copy()
    df["returned"] = df["returned"].astype(bool)

    # return handling
    if "return_handling" not in df:
        df["return_handling"] = 0.0
        rep.notes.append("No Return_Handling_Cost column: return handling cost assumed to be zero.")
    else:
        miss = df["return_handling"].isna()
        rep.add("Missing return handling cost", int(miss.sum()), "Assumed zero")
        df["return_handling"] = df["return_handling"].fillna(0.0)
        negrh = df["return_handling"] < 0
        rep.add("Negative return handling cost", int(negrh.sum()), "Set to zero")
        df.loc[negrh, "return_handling"] = 0.0
        stray = (~df["returned"]) & (df["return_handling"] > 0)
        rep.add("Return handling cost on an order not marked as returned", int(stray.sum()),
                "Kept as recorded (cost still counted)")

    # dates / hours
    if "order_date" in df:
        d = pd.to_datetime(df["order_date"], errors="coerce", format="mixed", dayfirst=False)
        rep.add("Unparseable Order_Date", int((d.isna() & df["order_date"].notna()).sum()) + int(
            df["order_date"].isna().sum()), "Kept; excluded from date filter and trend charts")
        df["order_date"] = d.dt.normalize()
    if "order_hour" in df:
        badh = df["order_hour"].notna() & ~df["order_hour"].between(0, 23)
        rep.add("Order_Hour outside 0-23", int(badh.sum()), "Treated as missing")
        df.loc[badh, "order_hour"] = np.nan

    # ratings
    if "rating" in df:
        badr = df["rating"].notna() & ~df["rating"].between(1, 5)
        rep.add("Customer_Rating outside 1-5", int(badr.sum()), "Treated as missing")
        df.loc[badr, "rating"] = np.nan
        rep.add("Missing Customer_Rating (customer did not rate)", int(df["rating"].isna().sum()),
                "Not imputed; averages use rated orders only")

    # delivery
    for c in ("promised_hours", "actual_hours", "distance_km"):
        if c in df:
            badd = df[c] < 0
            rep.add(f"Negative {SCHEMA[c][0]}", int(badd.sum()), "Treated as missing")
            df.loc[badd, c] = np.nan

    # return reasons
    if "return_reason" in df:
        stray = (~df["returned"]) & df["return_reason"].notna()
        rep.add("Return reason on an order not marked as returned", int(stray.sum()), "Reason ignored")
        df.loc[~df["returned"], "return_reason"] = pd.NA
        miss = df["returned"] & df["return_reason"].isna()
        rep.add("Returned order without a reason", int(miss.sum()), "Labelled 'Not recorded'")
        df.loc[miss, "return_reason"] = "Not recorded"
        rr, merges = _harmonise(df["return_reason"].dropna())
        df.loc[rr.index, "return_reason"] = rr
        for lab, canon, cnt in merges:
            rep.add(f"Inconsistent return reason label '{lab}'", cnt, f"Merged into '{canon}'")

    # consistency checks (informational)
    if "list_price" in df:
        mism = (df["units"] * df["list_price"] - df["gross"]).abs() > 1.0
        rep.add("Gross sales differ from Units x List price by more than 1", int(mism.sum()),
                "Kept; Gross_Sales used as recorded")
    df = enrich(df)
    if "discount_pct_file" in df:
        dev = (df["discount_pct_file"] - df["discount_pct"]).abs()
        rep.notes.append(
            f"Recorded Discount_Pct differs from the effective discount (Gross - Net) / Gross by at most "
            f"{dev.max():.2f} percentage points (rounding). The app uses the effective discount.")
    rep.rows_out = len(df)
    rep.reconciliation = reconcile(df)
    return df.reset_index(drop=True), rep


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived financial and operational columns."""
    df = df.copy()
    ret = df["returned"].to_numpy(bool)
    df["discount"] = df["gross"] - df["net_sales"]
    df["discount_pct"] = np.where(df["gross"] > 0, df["discount"] / df["gross"] * 100, 0.0)
    df["cogs"] = df["units"] * df["unit_cost"]
    df["returned_sales"] = np.where(ret, df["net_sales"], 0.0)
    df["revenue"] = df["net_sales"] - df["returned_sales"]
    df["profit"] = df["revenue"] - df["cogs"] - df["delivery_cost"] - df["return_handling"]

    edges = DISCOUNT_EDGES + [np.inf]
    labels = [f"{a}-{b}%" for a, b in zip(DISCOUNT_EDGES[:-1], DISCOUNT_EDGES[1:])] + [f"{DISCOUNT_EDGES[-1]}%+"]
    df["discount_band"] = pd.cut(df["discount_pct"].round(6), edges, right=False, labels=labels)

    if "promised_hours" in df and "actual_hours" in df:
        known = df["promised_hours"].notna() & df["actual_hours"].notna()
        df["delivery_known"] = known
        df["delay_hours"] = df["actual_hours"] - df["promised_hours"]
        df["late"] = known & (df["delay_hours"] > 0)
        df["delivery_status"] = np.where(~known, "Unknown", np.where(df["late"], "Late", "On time"))
        df["delay_band"] = pd.cut(df["delay_hours"], [-np.inf, 0, 6, 12, 24, np.inf], right=True,
                                  labels=["On time/early", "Late 0-6h", "Late 6-12h", "Late 12-24h", "Late 24h+"])
    if "units" in df:
        df["units_band"] = pd.cut(df["units"], [0, 1, 2, 3, np.inf], labels=["1", "2", "3", "4+"])
    if "order_hour" in df:
        df["daypart"] = pd.cut(df["order_hour"], [-1, 5, 11, 17, 23],
                               labels=["Night (0-5)", "Morning (6-11)", "Afternoon (12-17)", "Evening (18-23)"])
    if "distance_km" in df and df["distance_km"].notna().sum() >= 8:
        try:
            df["distance_band"] = pd.qcut(df["distance_km"], 4, duplicates="drop")
            df["distance_band"] = df["distance_band"].cat.rename_categories(
                lambda iv: f"{iv.left:.1f}-{iv.right:.1f} km")
        except (ValueError, TypeError):
            pass
    return df


def reconcile(df: pd.DataFrame) -> dict | None:
    """Compare the app's profit with the file's own profit column, if present."""
    if "profit_file" not in df or df["profit_file"].notna().sum() == 0:
        return None
    m = df["profit_file"].notna()
    diff = (df.loc[m, "profit"] - df.loc[m, "profit_file"])
    tol = np.maximum(0.05, 0.0001 * df.loc[m, "net_sales"].abs())
    return {
        "rows_compared": int(m.sum()),
        "match_rate": float((diff.abs() <= tol).mean()),
        "app_total": float(df.loc[m, "profit"].sum()),
        "file_total": float(df.loc[m, "profit_file"].sum()),
        "max_abs_diff": float(diff.abs().max()),
    }


def available_dimensions(df: pd.DataFrame) -> dict[str, str]:
    out = {}
    for k, label in DIMENSIONS.items():
        if k in df and df[k].notna().any() and df[k].astype(str).nunique() >= 1:
            out[k] = label
    return out


# --------------------------------------------------------------------------
# Descriptive measures
# --------------------------------------------------------------------------

def _safe_div(a, b):
    return float(a) / float(b) if b else float("nan")


def kpis(df: pd.DataFrame) -> dict:
    n = len(df)
    k = {
        "orders": n,
        "units": float(df["units"].sum()),
        "gross": float(df["gross"].sum()),
        "discount": float(df["discount"].sum()),
        "net_sales": float(df["net_sales"].sum()),
        "returned_sales": float(df["returned_sales"].sum()),
        "revenue": float(df["revenue"].sum()),
        "cogs": float(df["cogs"].sum()),
        "delivery": float(df["delivery_cost"].sum()),
        "return_handling": float(df["return_handling"].sum()),
        "profit": float(df["profit"].sum()),
        "returns": int(df["returned"].sum()),
    }
    k["margin"] = _safe_div(k["profit"], k["net_sales"])
    k["margin_on_revenue"] = _safe_div(k["profit"], k["revenue"])
    k["discount_rate"] = _safe_div(k["discount"], k["gross"])
    k["return_rate"] = _safe_div(k["returns"], n)
    k["return_value_rate"] = _safe_div(k["returned_sales"], k["net_sales"])
    k["aov"] = _safe_div(k["net_sales"], n)
    k["profit_per_order"] = _safe_div(k["profit"], n)
    k["loss_on_returns"] = float(-df.loc[df["returned"], "profit"].sum())
    k["profit_on_kept"] = float(df.loc[~df["returned"], "profit"].sum())
    k["loss_making_orders"] = int((df["profit"] < 0).sum())
    if "late" in df and df["delivery_known"].any():
        known = df["delivery_known"]
        k["late_rate"] = float(df.loc[known, "late"].mean())
        k["on_time_rate"] = 1 - k["late_rate"]
        k["avg_delivery_hours"] = float(df.loc[known, "actual_hours"].mean())
        k["avg_delay_late"] = float(df.loc[df["late"], "delay_hours"].mean()) if df["late"].any() else 0.0
    if "rating" in df:
        k["avg_rating"] = float(df["rating"].mean()) if df["rating"].notna().any() else float("nan")
        k["rating_coverage"] = float(df["rating"].notna().mean())
    return k


def segment_table(df: pd.DataFrame, dim: str, min_orders: int = 1) -> pd.DataFrame:
    """Profitability table for one dimension (or list of dimensions)."""
    dims = [dim] if isinstance(dim, str) else list(dim)
    # one vectorised sum over a numeric frame (much faster than many named aggregations)
    num = {"orders": np.ones(len(df))}
    for out, src in (("units", "units"), ("gross", "gross"), ("discount", "discount"), ("net_sales", "net_sales"),
                     ("returned_sales", "returned_sales"), ("revenue", "revenue"), ("cogs", "cogs"),
                     ("delivery", "delivery_cost"), ("return_handling", "return_handling"), ("profit", "profit"),
                     ("returns", "returned")):
        num[out] = df[src].to_numpy(float)
    if "late" in df:
        num["late"] = df["late"].to_numpy(float)
        num["delivery_known"] = df["delivery_known"].to_numpy(float)
    if "rating" in df:
        r = df["rating"].to_numpy(float)
        num["_rsum"] = np.nan_to_num(r)
        num["_rn"] = (~np.isnan(r)).astype(float)
    keys = [df[d].reset_index(drop=True) for d in dims]
    t = pd.DataFrame(num).groupby(keys, observed=True, dropna=False).sum()
    if "_rsum" in t:
        t["avg_rating"] = t["_rsum"] / t["_rn"].replace(0, np.nan)
        t = t.drop(columns=["_rsum", "_rn"])
    t = t[t["orders"] >= min_orders]
    t["margin"] = t["profit"] / t["net_sales"].where(t["net_sales"] != 0)
    t["discount_rate"] = t["discount"] / t["gross"]
    t["return_rate"] = t["returns"] / t["orders"]
    t["profit_per_order"] = t["profit"] / t["orders"]
    tot = df["profit"].sum()
    t["profit_share"] = t["profit"] / tot if tot else np.nan
    t["net_sales_share"] = t["net_sales"] / df["net_sales"].sum()
    if "late" in df:
        t["late_rate"] = t["late"] / t["delivery_known"].replace(0, np.nan)
    return t.reset_index()


def driver_strength(df: pd.DataFrame, dims: dict[str, str]) -> pd.DataFrame:
    """How strongly profit margin varies across the segments of each dimension.

    Dispersion = net-sales-weighted mean absolute gap between segment margin
    and overall margin (in percentage points). Higher = segments differ more.
    """
    overall = _safe_div(df["profit"].sum(), df["net_sales"].sum())
    rows = []
    for d, label in dims.items():
        if d == "return_reason":
            continue
        t = segment_table(df, d)
        t = t[t["net_sales"] > 0]
        if len(t) < 2:
            continue
        w = t["net_sales"] / t["net_sales"].sum()
        disp = float((w * (t["margin"] - overall).abs()).sum())
        best = t.loc[t["margin"].idxmax()]
        worst = t.loc[t["margin"].idxmin()]
        rows.append({"dim": d, "Dimension": label, "Segments": len(t), "Margin dispersion (pp)": disp * 100,
                     "Best segment": str(best[d]), "Best margin": best["margin"],
                     "Worst segment": str(worst[d]), "Worst margin": worst["margin"],
                     "Loss-making segments": int((t["profit"] < 0).sum())})
    if not rows:
        return pd.DataFrame(columns=["dim", "Dimension", "Segments", "Margin dispersion (pp)", "Best segment",
                                     "Best margin", "Worst segment", "Worst margin", "Loss-making segments"])
    return pd.DataFrame(rows).sort_values("Margin dispersion (pp)", ascending=False).reset_index(drop=True)


def profit_bridge(k: dict) -> list[tuple[str, float]]:
    return [("Gross sales", k["gross"]), ("Discounts", -k["discount"]), ("Returned sales reversed", -k["returned_sales"]),
            ("Product cost", -k["cogs"]), ("Delivery cost", -k["delivery"]),
            ("Return handling", -k["return_handling"]), ("Contribution profit", k["profit"])]


# --------------------------------------------------------------------------
# Formatting helpers (shared by insights and UI)
# --------------------------------------------------------------------------

def inr(v: float, signed: bool = False) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    sign = "-" if v < 0 else ("+" if signed and v > 0 else "")
    a = abs(v)
    if a >= 1e7:
        s = f"₹{a / 1e7:,.2f} Cr"
    elif a >= 1e5:
        s = f"₹{a / 1e5:,.2f} L"
    else:
        s = f"₹{a:,.0f}"
    return sign + s


def pct(v: float, digits: int = 1, signed: bool = False) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{v * 100:+.{digits}f}%" if signed else f"{v * 100:.{digits}f}%"


# --------------------------------------------------------------------------
# Management insights (all computed from the data)
# --------------------------------------------------------------------------

def generate_insights(df: pd.DataFrame) -> list[dict]:
    k = kpis(df)
    out: list[dict] = []
    if k["gross"] <= 0:
        return out

    def per100(x):
        return x / k["gross"] * 100

    out.append({
        "kind": "info", "title": "Where each ₹100 of list-price sales goes",
        "body": (f"Net sales of {inr(k['net_sales'])} produced a contribution profit of {inr(k['profit'])}, "
                 f"a margin of {pct(k['margin'])} on net sales. Out of every ₹100 of gross (list-price) sales: "
                 f"₹{per100(k['discount']):.1f} is given away as discounts, ₹{per100(k['returned_sales']):.1f} is "
                 f"reversed through returns, ₹{per100(k['cogs']):.1f} is product cost, "
                 f"₹{per100(k['delivery']):.1f} delivery and ₹{per100(k['return_handling']):.1f} return handling, "
                 f"leaving ₹{per100(k['profit']):.1f} of profit.")})

    # returns
    if k["returns"] > 0 and k["profit_on_kept"] > 0:
        body = (f"{pct(k['return_rate'])} of orders were returned. Because the sale is reversed while product, "
                f"delivery and handling costs are still incurred, returned orders produced a net loss of "
                f"{inr(k['loss_on_returns'])}. That wiped out {pct(k['loss_on_returns'] / k['profit_on_kept'], 0)} "
                f"of the {inr(k['profit_on_kept'])} profit earned on orders that were kept.")
        if "return_reason" in df and df["returned"].any():
            rr = (df[df["returned"]].groupby("return_reason")["profit"].agg(["size", "sum"])
                  .sort_values("sum"))
            top = rr.head(2)
            body += " Costliest return reasons: " + "; ".join(
                f"{idx} ({int(r['size']):,} returns, {inr(-r['sum'])} loss)" for idx, r in top.iterrows()) + "."
        out.append({"kind": "warning", "title": "Returns are a major profit drain", "body": body})

    # discounts
    t = segment_table(df, "discount_band")
    t = t[t["orders"] > 0]
    if len(t) >= 2:
        neg = t[t["profit"] < 0]
        body = ("Margin by discount depth: " + ", ".join(
            f"{r['discount_band']}: {pct(r['margin'])}" for _, r in t.iterrows()) + ".")
        if len(neg):
            body += (f" Orders discounted at {', '.join(map(str, neg['discount_band']))} lost "
                     f"{inr(-neg['profit'].sum())} in total ({int(neg['orders'].sum()):,} orders, "
                     f"{pct(neg['orders'].sum() / k['orders'])} of all orders).")
        hi_ret = t.loc[t["return_rate"].idxmax()]
        lo_ret = t.loc[t["return_rate"].idxmin()]
        if hi_ret["return_rate"] - lo_ret["return_rate"] > 0.02:
            body += (f" Return rates also differ: {pct(hi_ret['return_rate'])} at {hi_ret['discount_band']} vs "
                     f"{pct(lo_ret['return_rate'])} at {lo_ret['discount_band']}.")
        kind = "warning" if (len(neg) or t["margin"].iloc[0] - t["margin"].iloc[-1] > 0.1) else "info"
        out.append({"kind": kind, "title": "Discount depth and profitability", "body": body})

    # driver ranking
    dims = {d: l for d, l in available_dimensions(df).items()
            if d in ("campaign", "category", "product", "channel", "city")}
    ds = driver_strength(df, dims)
    if len(ds):
        top = ds.iloc[0]
        body = (f"Profit margins differ most across **{top['Dimension'].lower()}** "
                f"(from {pct(top['Worst margin'])} for {top['Worst segment']} to {pct(top['Best margin'])} for "
                f"{top['Best segment']}).")
        if len(ds) > 1:
            low = ds.iloc[-1]
            body += (f" They differ least across {low['Dimension'].lower()} (average gap of "
                     f"{low['Margin dispersion (pp)']:.1f} percentage points from the overall margin), so "
                     f"{low['Dimension'].lower()} is not a primary driver.")
        out.append({"kind": "info", "title": "Which business dimensions matter most", "body": body})

    for d, label in dims.items():
        st_ = segment_table(df, d)
        loss = st_[st_["profit"] < 0].sort_values("profit")
        if len(loss):
            out.append({"kind": "warning", "title": f"Loss-making {label.lower()} segments",
                        "body": ", ".join(f"{r[d]} ({inr(r['profit'])} on {inr(r['net_sales'])} net sales, margin "
                                          f"{pct(r['margin'])})" for _, r in loss.head(5).iterrows()) + "."})

    if "campaign" in df and "category" in df:
        cc = segment_table(df, ["campaign", "category"], min_orders=max(20, int(0.002 * len(df))))
        worst = cc.sort_values("margin").head(3)
        if len(worst):
            out.append({"kind": "info", "title": "Weakest campaign x category combinations",
                        "body": "; ".join(f"{r['campaign']} / {r['category']}: margin {pct(r['margin'])}, "
                                          f"profit {inr(r['profit'])}" for _, r in worst.iterrows()) + "."})

    if "product" in df:
        pt = segment_table(df, "product")
        pt = pt[pt["net_sales"] > 0].sort_values("margin")
        if len(pt) >= 3:
            low = pt.head(3)
            out.append({"kind": "info", "title": "Lowest-margin products",
                        "body": "; ".join(f"{r['product']}: margin {pct(r['margin'])} on "
                                          f"{pct(r['net_sales_share'])} of net sales, discount "
                                          f"{pct(r['discount_rate'])}, return rate {pct(r['return_rate'])}"
                                          for _, r in low.iterrows()) + "."})

    # delivery and satisfaction
    if "late_rate" in k and df["late"].any() and (~df["late"] & df["delivery_known"]).any():
        known = df[df["delivery_known"]]
        lt, ot = known[known["late"]], known[~known["late"]]
        body = (f"{pct(k['late_rate'])} of orders arrived later than promised (late by "
                f"{k['avg_delay_late']:.1f} hours on average). Late orders had a return rate of "
                f"{pct(lt['returned'].mean())} vs {pct(ot['returned'].mean())} for on-time orders")
        if "rating" in df and lt["rating"].notna().any() and ot["rating"].notna().any():
            body += (f", and an average rating of {lt['rating'].mean():.2f} vs {ot['rating'].mean():.2f}")
        body += "."
        if "delay_band" in df:
            db = segment_table(known, "delay_band")
            worst = db.iloc[-1] if len(db) else None
            if worst is not None and worst["orders"] > 0 and "avg_rating" in db:
                body += (f" In the most delayed group ({worst['delay_band']}, {int(worst['orders']):,} orders) "
                         f"the return rate was {pct(worst['return_rate'])} and the average rating "
                         f"{worst['avg_rating']:.2f}.")
        if "campaign" in df:
            cl = segment_table(known, "campaign")
            if "late_rate" in cl and len(cl) > 1:
                w = cl.loc[cl["late_rate"].idxmax()]
                body += f" Late deliveries are most frequent for {w['campaign']} orders ({pct(w['late_rate'])})."
        out.append({"kind": "warning" if k["late_rate"] > 0.2 else "info",
                    "title": "Delivery performance and customer satisfaction", "body": body})

    if "rating" in df and df["rating"].notna().any():
        body = (f"Average rating is {k['avg_rating']:.2f} / 5 from the {pct(k['rating_coverage'], 0)} of orders "
                "that were rated.")
        if "discount_band" in df:
            rb = df.groupby("discount_band", observed=True)["rating"].mean().dropna()
            if len(rb) > 1:
                body += (f" Ratings range from {rb.min():.2f} ({rb.idxmin()} discount) to {rb.max():.2f} "
                         f"({rb.idxmax()} discount).")
        out.append({"kind": "info", "title": "Customer satisfaction", "body": body})

    out.append({"kind": "caution", "title": "How to read these findings",
                "body": "These are historical associations in the uploaded data, not proven cause and effect. "
                        "For example, deep discounts, a particular campaign and late delivery may occur together, "
                        "so their separate effects cannot be isolated from this data alone. Use the What-if and "
                        "Goal-seek tabs to explore decisions under stated assumptions, and test changes "
                        "(e.g. as a controlled pilot) before rolling them out."})
    return out


# --------------------------------------------------------------------------
# Scenario model
# --------------------------------------------------------------------------

LEVERS = {
    # key: (label, unit, help)
    "discount_cap_pct": ("Maximum discount allowed", "%",
                         "Discounts above this level are reduced to the cap."),
    "discount_cut_pp": ("Reduce discounts in selected campaigns by", "pp",
                        "Percentage points removed from every discount in the selected campaigns (not below 0)."),
    "return_prevent_pct": ("Prevent returns (selected reasons)", "%",
                           "Share of returns with the selected reasons that are avoided (e.g. better size "
                           "guides, quality checks, accurate product pages)."),
    "late_fix_pct": ("Late deliveries made on time", "%",
                     "Share of late deliveries converted to on-time."),
    "product_cost_cut_pct": ("Product cost reduction (selected categories)", "%",
                             "Lower unit cost through supplier negotiation or sourcing."),
    "delivery_cost_cut_pct": ("Delivery cost reduction", "%", "Lower delivery cost per order."),
    "salvage_pct": ("Product cost recovered on returns", "%",
                    "Share of product cost recovered by restocking, refurbishing or liquidating returned items. "
                    "Historical data assumes 0% (returned goods are fully written off)."),
}


@dataclass(frozen=True)
class Levers:
    discount_cap_pct: float = 100.0
    discount_cut_pp: float = 0.0
    return_prevent_pct: float = 0.0
    late_fix_pct: float = 0.0
    product_cost_cut_pct: float = 0.0
    delivery_cost_cut_pct: float = 0.0
    salvage_pct: float = 0.0

    def is_baseline(self) -> bool:
        return self == Levers()


@dataclass(frozen=True)
class Scope:
    cut_campaigns: tuple | None = None  # None = all orders
    return_reasons: tuple | None = None
    cost_categories: tuple | None = None


@dataclass(frozen=True)
class Assumptions:
    volume_loss_per_pp: float = 1.0  # % of affected orders lost per percentage point of discount removed
    late_fix_prevents_late_returns: bool = True


LATE_REASON = re.compile(r"late|delay|slow", re.I)


class ScenarioModel:
    """Order-level, expected-value scenario model.

    Every lever is applied to each historical order simultaneously, so
    interactions are captured and no benefit is counted twice:

    * new discount d1 = min(d0, cap) - cut (selected campaigns), floored at 0
    * order retention w = max(0, 1 - e x discount points removed)  (demand assumption)
    * net sales  = gross x (1 - d1)
    * return probability r1 = r0 x (1 - p), p = 1 - (1 - p_reason)(1 - p_late)
    * profit = w x [net x (1 - r1) - cogs + salvage x cogs x r1 - delivery - handling x (r1/r0)]
    """

    def __init__(self, df: pd.DataFrame, scope: Scope = Scope(), asm: Assumptions = Assumptions()):
        self.scope, self.asm = scope, asm
        self.n = len(df)
        f = lambda c: df[c].to_numpy(float)  # noqa: E731
        self.gross, self.net0, self.units = f("gross"), f("net_sales"), f("units")
        self.uc, self.deliv, self.rh = f("unit_cost"), f("delivery_cost"), f("return_handling")
        self.d0 = np.clip(np.where(self.gross > 0, 1 - self.net0 / self.gross, 0.0), 0, 1)
        self.ret = df["returned"].to_numpy(bool).astype(float)
        self.max_discount_pct = float(self.d0.max() * 100) if self.n else 0.0

        def sel(col, values):
            if values is None or col not in df:
                return np.ones(self.n)
            return df[col].isin(list(values)).to_numpy(bool).astype(float)

        self.camp_sel = sel("campaign", scope.cut_campaigns)
        self.cat_sel = sel("category", scope.cost_categories)
        if "return_reason" in df:
            reason = df["return_reason"].fillna("").astype(str)
            self.reason_sel = sel("return_reason", scope.return_reasons) * self.ret
            self.late_reason = reason.str.contains(LATE_REASON).to_numpy(bool).astype(float) * self.ret
        else:
            self.reason_sel = self.ret.copy() if scope.return_reasons is None else np.zeros(self.n)
            self.late_reason = np.zeros(self.n)
        if "late" in df:
            self.late = df["late"].to_numpy(bool).astype(float)
            self.dknown = df["delivery_known"].to_numpy(bool).astype(float)
        else:
            self.late = np.zeros(self.n)
            self.dknown = np.zeros(self.n)
        self.rating = df["rating"].to_numpy(float) if "rating" in df else None

    # ---- core arrays ---------------------------------------------------
    def _discount(self, lev: Levers):
        cap = lev.discount_cap_pct / 100
        d1 = np.minimum(self.d0, cap)
        if lev.discount_cut_pp:
            d1 = np.where(self.camp_sel > 0, np.maximum(d1 - lev.discount_cut_pp / 100, 0.0), d1)
        d1 = np.minimum(d1, self.d0)
        return d1

    def _prevent(self, lev: Levers):
        p_reason = lev.return_prevent_pct / 100 * self.reason_sel
        p_late = (lev.late_fix_pct / 100 * self.late * self.late_reason
                  if self.asm.late_fix_prevents_late_returns else 0.0)
        return 1 - (1 - p_reason) * (1 - p_late)

    def arrays(self, lev: Levers) -> dict:
        d1 = self._discount(lev)
        removed_pp = (self.d0 - d1) * 100
        w = np.clip(1 - self.asm.volume_loss_per_pp / 100 * removed_pp, 0.0, 1.0)
        net1 = np.where(removed_pp > 0, self.gross * (1 - d1), self.net0)
        cogs1 = self.units * self.uc * (1 - lev.product_cost_cut_pct / 100 * self.cat_sel)
        deliv1 = self.deliv * (1 - lev.delivery_cost_cut_pct / 100)
        p = self._prevent(lev)
        r1 = self.ret * (1 - p)
        rh1 = np.where(self.ret > 0, self.rh * (1 - p), self.rh)
        salv = lev.salvage_pct / 100 * cogs1 * r1
        rev1 = net1 * (1 - r1)
        profit = w * (rev1 - cogs1 - deliv1 - rh1 + salv)
        late1 = self.late * (1 - lev.late_fix_pct / 100)
        return dict(w=w, d1=d1, net=net1, cogs=cogs1, deliv=deliv1, r1=r1, rh=rh1, salv=salv, rev=rev1,
                    profit=profit, late1=late1)

    def evaluate(self, lev: Levers) -> dict:
        a = self.arrays(lev)
        w = a["w"]
        t = {
            "orders": float(w.sum()),
            "gross": float((w * self.gross).sum()),
            "net_sales": float((w * a["net"]).sum()),
            "returned_sales": float((w * a["net"] * a["r1"]).sum()),
            "revenue": float((w * a["rev"]).sum()),
            "cogs": float((w * a["cogs"]).sum()),
            "salvage": float((w * a["salv"]).sum()),
            "delivery": float((w * a["deliv"]).sum()),
            "return_handling": float((w * a["rh"]).sum()),
            "profit": float(a["profit"].sum()),
            "returns": float((w * a["r1"]).sum()),
        }
        t["discount"] = t["gross"] - t["net_sales"]
        t["margin"] = _safe_div(t["profit"], t["net_sales"])
        t["return_rate"] = _safe_div(t["returns"], t["orders"])
        t["discount_rate"] = _safe_div(t["discount"], t["gross"])
        known = (w * self.dknown).sum()
        t["late_rate"] = _safe_div((w * a["late1"] * self.dknown).sum(), known) if known else float("nan")
        t["on_time_rate"] = 1 - t["late_rate"] if known else float("nan")
        t["avg_discount_pct"] = _safe_div((w * a["d1"]).sum() * 100, t["orders"])
        return t

    def standalone(self, lev: Levers) -> tuple[dict, list[dict]]:
        """Impact of each lever alone and the interaction term (sums exactly to the combined change)."""
        base = self.evaluate(Levers())
        combined = self.evaluate(lev)
        rows, total = [], 0.0
        for key in LEVERS:
            val = getattr(lev, key)
            if val == getattr(Levers(), key):
                continue
            single = self.evaluate(replace(Levers(), **{key: val}))
            delta = single["profit"] - base["profit"]
            total += delta
            rows.append({"lever": key, "Lever": LEVERS[key][0], "Setting": val, "Profit change": delta})
        if rows:
            rows.append({"lever": "interaction", "Lever": "Interaction between levers", "Setting": None,
                         "Profit change": combined["profit"] - base["profit"] - total})
        return combined, rows

    # ---- goal seek -----------------------------------------------------
    def upper_bound(self, limits: dict, target_kind: str, target: float) -> float:
        """Rigorous upper bound of the goal objective over ALL lever settings within limits.

        Objective: profit - T (profit target) or profit - m x net sales (margin target).
        Each order is optimised independently (a relaxation of any uniform policy),
        so no feasible lever combination can exceed this bound.
        """
        m = target if target_kind == "margin" else 0.0
        cap_min = limits.get("discount_cap_pct", self.max_discount_pct)
        cut_max = limits.get("discount_cut_pp", 0.0)
        lev_max = Levers(discount_cap_pct=cap_min, discount_cut_pp=cut_max,
                         return_prevent_pct=limits.get("return_prevent_pct", 0.0),
                         late_fix_pct=limits.get("late_fix_pct", 0.0),
                         product_cost_cut_pct=limits.get("product_cost_cut_pct", 0.0),
                         delivery_cost_cut_pct=limits.get("delivery_cost_cut_pct", 0.0),
                         salvage_pct=limits.get("salvage_pct", 0.0))
        dmax = self.d0 - self._discount(lev_max)  # largest discount removal per order (fraction)
        cogs = self.units * self.uc * (1 - lev_max.product_cost_cut_pct / 100 * self.cat_sel)
        deliv = self.deliv * (1 - lev_max.delivery_cost_cut_pct / 100)
        s = lev_max.salvage_pct / 100
        v = self.asm.volume_loss_per_pp  # w = 1 - v * delta (delta as fraction)
        pmax = self._prevent(lev_max)
        best = np.full(self.n, -np.inf)
        # The objective is linear in the return probability r1, so its maximum lies at an end
        # point of r1's feasible range [r0 (1 - pmax), r0]. For a fixed r1 it is
        # w(delta) * (A + B delta) with w = 1 - v delta: a quadratic in delta, maximised over
        # {0, end point, vertex}.
        for r1 in (self.ret, self.ret * (1 - pmax)):
            rh = np.where(self.ret > 0, self.rh * r1, self.rh)
            coef = 1 - r1 - m
            fixed = cogs * (1 - s * r1) + deliv + rh
            a0 = self.net0 * coef - fixed  # delta = 0 uses the recorded net sales exactly
            A = self.gross * (1 - self.d0) * coef - fixed
            B = self.gross * coef
            hi = np.minimum(dmax, 1 / v) if v > 0 else dmax

            def val(dl):
                return np.clip(1 - v * dl, 0, 1) * (A + B * dl)

            cands = [a0, A, val(hi)]
            if v > 0:
                with np.errstate(divide="ignore", invalid="ignore"):
                    vert = (B - A * v) / (2 * B * v)
                vert = np.clip(np.nan_to_num(vert, nan=0.0, posinf=0.0, neginf=0.0), 0, hi)
                cands.append(val(vert))
            # delta > 0 is only possible where the limits allow removing discount
            stacked = np.vstack([cands[0]] + [np.where(dmax > 0, c, -np.inf) for c in cands[1:]])
            best = np.maximum(best, stacked.max(axis=0))
        total = float(best.sum())
        return total - (target if target_kind == "profit" else 0.0)


GOAL_LEVERS = ["discount_cap_pct", "discount_cut_pp", "return_prevent_pct", "late_fix_pct",
               "product_cost_cut_pct", "delivery_cost_cut_pct", "salvage_pct"]


@dataclass
class GoalResult:
    status: str  # already_met | found | proven_unattainable | not_found | invalid
    message: str
    target_kind: str
    target: float
    baseline: dict
    plan: Levers | None = None
    plan_totals: dict | None = None
    best_found: dict | None = None
    bound_objective: float | None = None
    single_lever: list[dict] = field(default_factory=list)


def goal_seek(model: ScenarioModel, target_kind: str, target: float, limits: dict) -> GoalResult:
    """Find a lean lever combination within limits that reaches a profit or margin target.

    limits: {lever_key: limit}; for discount_cap_pct the limit is the LOWEST cap
    allowed, for the others the HIGHEST change allowed. Levers not in limits are fixed.
    Method: coordinate-ascent search for the best achievable plan, then
    scaling back along the path from baseline and trimming each lever to the
    smallest value that still meets the target. If not reached, a rigorous
    upper bound decides whether the target is provably unattainable.
    """
    base = model.evaluate(Levers())
    if target_kind == "margin" and not (-1 < target < 1):
        return GoalResult("invalid", "Target margin must be between -100% and 100%.", target_kind, target, base)
    keys = [k for k in GOAL_LEVERS if k in limits]
    maxd = model.max_discount_pct
    ub = []
    for k in keys:
        if k == "discount_cap_pct":
            ub.append(max(0.0, maxd - max(0.0, min(limits[k], 100.0))))
        else:
            ub.append(max(0.0, min(limits[k], 100.0)))
    ub = np.array(ub, float)

    def to_lev(x):
        kw = {}
        for k, val in zip(keys, x):
            kw[k] = (maxd - val) if k == "discount_cap_pct" else float(val)
            if k == "discount_cap_pct" and val <= 0:
                kw[k] = 100.0
        return Levers(**kw)

    def obj(t):
        if t["net_sales"] <= 0 or t["orders"] <= 0:
            return -np.inf
        return t["profit"] - target if target_kind == "profit" else t["profit"] - target * t["net_sales"]

    cache: dict[tuple, tuple[float, dict]] = {}

    def g(x):
        key = tuple(np.round(x, 9))
        if key not in cache:
            t = model.evaluate(to_lev(x))
            cache[key] = (obj(t), t)
        return cache[key]

    x0 = np.zeros(len(keys))
    g0, _ = g(x0)
    if g0 >= 0:
        return GoalResult("already_met", "The current (baseline) performance already meets this target.",
                          target_kind, target, base, plan=Levers(), plan_totals=base)

    # single-lever analysis
    singles = []
    for j, k in enumerate(keys):
        grid = np.linspace(0, ub[j], 41)
        vals = []
        for v_ in grid:
            x = x0.copy(); x[j] = v_
            vals.append(g(x)[0])
        hit = next((i for i, val in enumerate(vals) if val >= 0), None)
        if hit is None:
            ib = int(np.argmax(vals))
            x = x0.copy(); x[j] = grid[ib]
            singles.append({"lever": k, "reachable": False, "level": None, "best_profit": g(x)[1]["profit"],
                            "best_margin": g(x)[1]["margin"]})
        else:
            lo, hi = (grid[hit - 1] if hit > 0 else 0.0), grid[hit]
            for _ in range(30):
                mid = (lo + hi) / 2
                x = x0.copy(); x[j] = mid
                if g(x)[0] >= 0:
                    hi = mid
                else:
                    lo = mid
            x = x0.copy(); x[j] = hi
            singles.append({"lever": k, "reachable": True, "level": float(getattr(to_lev(x), k)),
                            "best_profit": g(x)[1]["profit"], "best_margin": g(x)[1]["margin"]})

    # coordinate ascent for the best achievable combination
    x = x0.copy()
    gbest = g0
    for _ in range(4):
        improved = False
        for j in range(len(keys)):
            grid = np.linspace(0, ub[j], 21)
            best_v, best_val = x[j], gbest
            for v_ in grid:
                xt = x.copy(); xt[j] = v_
                val = g(xt)[0]
                if val > best_val + 1e-6:
                    best_v, best_val = v_, val
            if best_val > gbest + 1e-6:
                x[j], gbest, improved = best_v, best_val, True
        if not improved:
            break
    best_t = g(x)[1]

    if gbest >= 0:
        # scale back towards baseline: smallest t with g(t*x) >= 0
        ts = np.linspace(0, 1, 41)
        hit = next(i for i, t_ in enumerate(ts) if g(t_ * x)[0] >= 0 or i == len(ts) - 1)
        lo, hi = (ts[hit - 1] if hit > 0 else 0.0), ts[hit]
        if g(hi * x)[0] < 0:
            hi = 1.0
        for _ in range(30):
            mid = (lo + hi) / 2
            if g(mid * x)[0] >= 0:
                hi = mid
            else:
                lo = mid
        xp = hi * x
        # trim each lever to the smallest value that still meets the target
        for j in range(len(keys)):
            if xp[j] <= 0:
                continue
            xt = xp.copy(); xt[j] = 0.0
            if g(xt)[0] >= 0:
                xp = xt
                continue
            lo, hi = 0.0, xp[j]
            for _ in range(30):
                mid = (lo + hi) / 2
                xt = xp.copy(); xt[j] = mid
                if g(xt)[0] >= 0:
                    hi = mid
                else:
                    lo = mid
            xp[j] = hi
        plan = to_lev(xp)
        # round each setting to one decimal in its own units (towards more effort) if that still works
        rounded = {}
        for j, k in enumerate(keys):
            v_ = getattr(plan, k)
            if k == "discount_cap_pct":
                rounded[k] = 100.0 if v_ >= 100 else max(float(limits[k]), math.floor(v_ * 10 + 1e-9) / 10)
            else:
                rounded[k] = min(float(limits[k]), math.ceil(v_ * 10 - 1e-9) / 10)
        rplan = Levers(**rounded)
        if obj(model.evaluate(rplan)) >= 0:
            plan = rplan
        plan = Levers(**{k: float(v_) for k, v_ in asdict(plan).items()})
        tot = model.evaluate(plan)
        if obj(tot) >= 0:
            return GoalResult("found", "A combination of changes within your limits reaches the target "
                                       "under the stated assumptions.", target_kind, target, base, plan=plan,
                              plan_totals=tot, best_found=best_t, single_lever=singles)

    bound = model.upper_bound({k: limits[k] for k in keys}, target_kind, target)
    if bound < -1e-6 * max(1.0, abs(base["profit"])):
        return GoalResult(
            "proven_unattainable",
            "The target cannot be reached with the selected levers within your limits. This is proven: "
            "even optimising every order individually (more favourable than any real policy) falls short.",
            target_kind, target, base, best_found=best_t, bound_objective=bound, single_lever=singles)
    return GoalResult(
        "not_found",
        "The search did not find a combination that reaches the target, but it is NOT proven impossible: "
        "a theoretical upper bound is above the target. Try widening limits or adding levers.",
        target_kind, target, base, best_found=best_t, bound_objective=bound, single_lever=singles)


def levers_to_dict(lev: Levers) -> dict:
    return asdict(lev)
