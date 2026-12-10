"""
growth.py - parsing and analysis of yeast OD600 growth curves.

Works without Streamlit, so it can also be imported in a notebook or script:

    from growth import read_plate_file, analyse_plate
    data = read_plate_file("my_export.xlsx")
    results = analyse_plate(data.od, blank_wells=["B6"])
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

WELL_RE = re.compile(r"^([A-Pa-p])\s*0?(\d{1,2})$")


# ----------------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------------
@dataclass
class PlateData:
    od: pd.DataFrame                    # index = time [h], columns = wells, values = raw OD
    temperature: pd.Series | None       # index = time [h]
    metadata: dict = field(default_factory=dict)
    sheet: str = ""
    block_label: str = ""


def _norm_well(name) -> str | None:
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return None
    m = WELL_RE.match(str(name).strip())
    if not m:
        return None
    return f"{m.group(1).upper()}{int(m.group(2))}"


def _time_to_hours(values: pd.Series, header: str) -> pd.Series:
    """Convert the time column to hours. Handles seconds/minutes/hours headers,
    Excel time-of-day / timedelta cells and 'hh:mm:ss' strings."""
    h = header.lower()
    first = values.dropna().iloc[0] if values.notna().any() else None

    # datetime.time / timedelta / "hh:mm:ss" strings
    if first is not None and not isinstance(first, (int, float, np.number)):
        td = pd.to_timedelta(values.astype(str), errors="coerce")
        if td.notna().sum() > 0:
            return td.dt.total_seconds() / 3600.0

    v = pd.to_numeric(values, errors="coerce").astype(float)
    if "[s]" in h or "(s)" in h or "sec" in h:
        return v / 3600.0
    if "min" in h:
        return v / 60.0
    if "[h]" in h or "(h)" in h or "hour" in h:
        return v
    # unknown unit: guess from the total span (a growth run is ~2-100 h)
    span = v.max() - v.min()
    if span > 2000:      # must be seconds
        return v / 3600.0
    if span > 100:       # most likely minutes
        return v / 60.0
    return v


def _find_blocks(raw: pd.DataFrame):
    """Yield (header_row_idx, time_col_idx, label) for every kinetic data block.
    A block header is a row that has a 'Time' cell and at least one well name."""
    for i in range(len(raw)):
        row = raw.iloc[i]
        cells = [str(c).strip() if pd.notna(c) else "" for c in row]
        time_cols = [j for j, c in enumerate(cells) if c.lower().startswith("time")]
        n_wells = sum(1 for c in cells if _norm_well(c))
        if time_cols and n_wells >= 1:
            # label: nearest non-empty single-cell row above (Tecan puts "OD600" there)
            label = ""
            for k in range(i - 1, max(i - 4, -1), -1):
                above = [str(c).strip() for c in raw.iloc[k] if pd.notna(c) and str(c).strip()]
                if len(above) == 1:
                    label = above[0]
                    break
            yield i, time_cols[0], label


def _parse_metadata(raw: pd.DataFrame, stop_row: int) -> dict:
    meta = {}
    for i in range(min(stop_row, len(raw))):
        vals = [c for c in raw.iloc[i].tolist() if pd.notna(c) and str(c).strip() != ""]
        if len(vals) == 2 and isinstance(vals[0], str):
            key = vals[0].strip().rstrip(":")
            val = vals[1]
            if ":" in key:                      # e.g. "Application: SparkControl" | "V3.1"
                key, extra = key.split(":", 1)
                val = f"{extra.strip()} {val}"
            if key not in meta:
                meta[key] = val
        elif len(vals) == 1 and isinstance(vals[0], str) and ":" in vals[0]:
            k, v = vals[0].split(":", 1)
            if v.strip():
                meta.setdefault(k.strip(), v.strip())
    return meta


def _parse_block(raw: pd.DataFrame, hdr: int, tcol: int) -> tuple[pd.DataFrame, pd.Series | None]:
    header = [str(c).strip() if pd.notna(c) else "" for c in raw.iloc[hdr]]
    body = raw.iloc[hdr + 1:]
    # block ends at the first row with an empty time cell
    end = len(body)
    for k, v in enumerate(body.iloc[:, tcol].tolist()):
        if pd.isna(v) or str(v).strip() == "":
            end = k
            break
    body = body.iloc[:end]

    t_h = _time_to_hours(body.iloc[:, tcol].reset_index(drop=True), header[tcol])

    wells = {}
    temp = None
    for j, name in enumerate(header):
        w = _norm_well(name)
        col = pd.to_numeric(body.iloc[:, j].reset_index(drop=True), errors="coerce")
        if w:
            wells[w] = col.values
        elif name.lower().startswith("temp"):
            temp = pd.Series(col.values, index=t_h.values, name="Temperature [°C]")

    od = pd.DataFrame(wells, index=t_h.values)
    od.index.name = "Time [h]"
    od = od[od.index.notna()]
    od = od.dropna(how="all")
    return od, temp


def read_plate_file(file, sheet: str | None = None) -> PlateData:
    """Read a plate-reader Excel/CSV export.

    Supported layouts
    * Tecan Spark / Infinite kinetic exports ("Cycle Nr. | Time [s] | Temp. [°C] | A1 | A2 ...")
    * Any sheet with a header row containing a 'Time ...' column and well-named columns (A1, B12 ...)
    """
    name = getattr(file, "name", str(file)).lower()
    if name.endswith((".csv", ".txt", ".tsv")):
        content = file.read() if hasattr(file, "read") else open(file, "rb").read()
        sep = "\t" if name.endswith((".tsv", ".txt")) else ","
        sheets = {"csv": pd.read_csv(io.BytesIO(content), header=None, sep=sep)}
    else:
        sheets = pd.read_excel(file, sheet_name=None, header=None)

    order = [sheet] if sheet else list(sheets)
    for sh in order:
        raw = sheets[sh]
        blocks = list(_find_blocks(raw))
        if not blocks:
            continue
        # prefer a block whose label mentions 600 / OD, else the first one
        pick = next((b for b in blocks if "600" in b[2] or "od" in b[2].lower()), blocks[0])
        hdr, tcol, label = pick
        od, temp = _parse_block(raw, hdr, tcol)
        if od.empty:
            continue
        meta = _parse_metadata(raw, hdr)
        return PlateData(od=od, temperature=temp, metadata=meta, sheet=sh, block_label=label)
    raise ValueError(
        "No kinetic data block found. The file needs a header row with a 'Time' column "
        "and well-named columns such as A1, A2 ... (as in a Tecan kinetic export)."
    )


# ----------------------------------------------------------------------------
# Plate helpers
# ----------------------------------------------------------------------------
def plate_dims(wells) -> tuple[list[str], list[int]]:
    rows = sorted({w[0] for w in wells})
    cols = sorted({int(w[1:]) for w in wells})
    # fill the gaps so the grid looks like a real plate
    rows = [chr(c) for c in range(ord(rows[0]), ord(rows[-1]) + 1)]
    cols = list(range(cols[0], cols[-1] + 1))
    return rows, cols


def well_sort_key(w: str):
    return (w[0], int(w[1:]))


def suggest_blanks(od: pd.DataFrame, max_rise: float = 0.05) -> list[str]:
    """Wells whose OD barely changes over the run are probably medium-only blanks."""
    rise = od.max() - od.iloc[: min(5, len(od))].median()
    return sorted([w for w, r in rise.items() if r < max_rise], key=well_sort_key)


# ----------------------------------------------------------------------------
# Growth analysis
# ----------------------------------------------------------------------------
@dataclass
class Settings:
    blank_mode: str = "wells"          # "wells" | "constant" | "none"
    blank_constant: float = 0.0
    blank_per_timepoint: bool = True   # subtract blank mean at each time point (vs. overall mean)
    smooth_points: int = 1             # rolling-median window (1 = off)
    window_h: float = 1.5              # sliding-window width for µmax
    od_min: float = 0.05               # blanked OD below this is ignored for µmax (noise floor)
    od_max: float = 1.0                # blanked OD above this is ignored (plate-reader non-linearity)
    r2_min: float = 0.98
    model: str = "none"                # "none" | "gompertz" | "logistic"


def blank_correct(od: pd.DataFrame, blank_wells: list[str], s: Settings) -> pd.DataFrame:
    if s.blank_mode == "wells" and blank_wells:
        b = od[blank_wells].mean(axis=1)
        if s.blank_per_timepoint:
            bc = od.sub(b, axis=0)
        else:
            bc = od - b.mean()
    elif s.blank_mode == "constant":
        bc = od - s.blank_constant
    else:
        bc = od.copy()
    if s.smooth_points and s.smooth_points > 1:
        bc = bc.rolling(s.smooth_points, center=True, min_periods=1).median()
    return bc


def _linfit(x, y):
    A = np.vstack([x, np.ones_like(x)]).T
    (m, c), res, *_ = np.linalg.lstsq(A, y, rcond=None)
    yhat = m * x + c
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return m, c, r2


def sliding_rates(t: np.ndarray, od: np.ndarray, s: Settings) -> pd.DataFrame:
    """Specific growth rate (slope of ln OD) in a sliding window centred on each point."""
    out = []
    half = s.window_h / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        ln = np.log(od)
    for i, tc in enumerate(t):
        m = (t >= tc - half) & (t <= tc + half) & np.isfinite(ln)
        if m.sum() < 4:
            out.append((tc, np.nan, np.nan, False))
            continue
        slope, icpt, r2 = _linfit(t[m], ln[m])
        valid = bool(
            (od[m].min() >= s.od_min) and (od[m].max() <= s.od_max)
            and np.isfinite(r2) and r2 >= s.r2_min
        )
        out.append((tc, slope, r2, valid))
    return pd.DataFrame(out, columns=["t", "mu", "r2", "valid"])


def gompertz(t, A, mu, lam):
    """Zwietering modified Gompertz for y = ln(OD/OD0)."""
    return A * np.exp(-np.exp(mu * np.e / A * (lam - t) + 1))


def logistic(t, A, mu, lam):
    """Zwietering modified logistic for y = ln(OD/OD0)."""
    return A / (1 + np.exp(4 * mu / A * (lam - t) + 2))


def fit_model(t, od, od0, kind):
    f = gompertz if kind == "gompertz" else logistic
    y = np.log(np.clip(od, 1e-4, None) / od0)
    m = np.isfinite(y)
    t, y = t[m], y[m]
    if len(t) < 6:
        return None
    A0 = max(float(np.nanmax(y)), 0.1)
    p0 = [A0, A0 / max(t.max() - t.min(), 1) * 3, t.min() + (t.max() - t.min()) * 0.2]
    try:
        p, _ = curve_fit(f, t, y, p0=p0, bounds=([0, 0, -5], [20, 5, t.max()]), maxfev=20000)
    except Exception:
        return None
    yhat = f(t, *p)
    r2 = 1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)
    return {"A": p[0], "mu": p[1], "lag": p[2], "r2": r2}


def analyse_well(t: np.ndarray, od: np.ndarray, s: Settings) -> dict:
    ok = np.isfinite(od)
    t, od = t[ok], od[ok]
    res = {
        "OD start": np.nan, "OD max": np.nan, "Time of OD max [h]": np.nan, "OD final": np.nan,
        "µmax [1/h]": np.nan, "Doubling time [min]": np.nan, "Time of µmax [h]": np.nan,
        "Fit window start [h]": np.nan, "Fit window end [h]": np.nan, "Fit R²": np.nan,
        "Lag time [h]": np.nan, "AUC [OD·h]": np.nan, "Fold change": np.nan, "Flag": "",
    }
    if len(t) < 5:
        res["Flag"] = "too few points"
        return res

    n0 = min(5, len(od))
    od0 = float(np.median(od[:n0]))
    imax = int(np.nanargmax(od))
    res.update({
        "OD start": od0,
        "OD max": float(od[imax]),
        "Time of OD max [h]": float(t[imax]),
        "OD final": float(np.median(od[-n0:])),
        "AUC [OD·h]": float(np.trapezoid(np.clip(od, 0, None), t)),
    })
    if od0 > 0:
        res["Fold change"] = res["OD max"] / od0

    rates = sliding_rates(t, od, s)
    v = rates[rates["valid"] & (rates["mu"] > 0)]
    if v.empty:
        res["Flag"] = "no exponential window (check OD range / R² threshold)"
    else:
        best = v.loc[v["mu"].idxmax()]
        tc = best["t"]
        m = (t >= tc - s.window_h / 2) & (t <= tc + s.window_h / 2)
        slope, icpt, r2 = _linfit(t[m], np.log(od[m]))
        res.update({
            "µmax [1/h]": slope,
            "Doubling time [min]": np.log(2) / slope * 60 if slope > 0 else np.nan,
            "Time of µmax [h]": tc,
            "Fit window start [h]": float(t[m].min()),
            "Fit window end [h]": float(t[m].max()),
            "Fit R²": r2,
            "_intercept": icpt,
        })
        # lag: where the exponential tangent crosses the starting OD
        if od0 > 0:
            lag = (np.log(od0) - icpt) / slope
            res["Lag time [h]"] = float(max(lag, 0.0))
        if res["OD max"] - od0 < 0.05:
            res["Flag"] = "little growth"
        elif od0 < 0.01:
            res["Flag"] = "start OD near blank: lag time uncertain"

    if s.model in ("gompertz", "logistic") and od0 > 0:
        fit = fit_model(t, od, od0, s.model)
        name = s.model.capitalize()
        if fit:
            res[f"{name} µmax [1/h]"] = fit["mu"]
            res[f"{name} lag [h]"] = fit["lag"]
            res[f"{name} A (ln OD/OD0)"] = fit["A"]
            res[f"{name} R²"] = fit["r2"]
            res["_model"] = fit
        else:
            res[f"{name} µmax [1/h]"] = np.nan
    return res


def analyse_plate(bc: pd.DataFrame, s: Settings, wells: list[str] | None = None) -> pd.DataFrame:
    wells = wells or list(bc.columns)
    t = bc.index.values.astype(float)
    rows = []
    for w in sorted(wells, key=well_sort_key):
        r = analyse_well(t, bc[w].values.astype(float), s)
        r["Well"] = w
        rows.append(r)
    df = pd.DataFrame(rows).set_index("Well")
    return df


def summarise_groups(results: pd.DataFrame, layout: dict[str, str]) -> pd.DataFrame:
    metrics = ["µmax [1/h]", "Doubling time [min]", "Lag time [h]", "OD max", "AUC [OD·h]"]
    metrics += [c for c in results.columns if c.endswith("µmax [1/h]") and c != "µmax [1/h]"]
    df = results.copy()
    df["Sample"] = [layout.get(w, w) for w in df.index]
    rows = []
    for g, sub in df.groupby("Sample", sort=False):
        row = {"Sample": g, "n wells": len(sub), "Wells": ", ".join(sub.index)}
        for m in metrics:
            vals = sub[m].dropna()
            row[f"{m} mean"] = vals.mean() if len(vals) else np.nan
            row[f"{m} SD"] = vals.std(ddof=1) if len(vals) > 1 else np.nan
            if m in ("µmax [1/h]", "Doubling time [min]") and len(vals) > 1 and vals.mean():
                row[f"{m} CV %"] = vals.std(ddof=1) / vals.mean() * 100
        rows.append(row)
    return pd.DataFrame(rows).set_index("Sample")
