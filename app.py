"""
Yeast growth-curve analyser (OD600) - Streamlit web app.

Run:   streamlit run app.py
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from growth import (
    Settings, analyse_plate, blank_correct, gompertz, logistic, plate_dims,
    read_plate_file, sliding_rates, suggest_blanks, summarise_groups, well_sort_key,
)

APP_DIR = Path(__file__).parent
EXAMPLE = APP_DIR / "example_data" / "example_OD600_timecourse.xlsx"
EXAMPLE_LAYOUT = APP_DIR / "example_data" / "example_layout.csv"
# Example plate: G1-G4 = design group; pSyn-GFP has two clones per group (same name = replicates).

# Categorical palette, fixed order (validated light-mode steps)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#8a8a8a"
GRID = "rgba(128,128,128,0.18)"

st.set_page_config(page_title="Yeast growth-curve analyser", page_icon="🧫", layout="wide")


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def style(fig: go.Figure, height: int = 420, **kw) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
        hoverlabel=dict(namelength=-1), **kw,
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False, ticks="outside")
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, ticks="outside")
    return fig


LOG_TICKS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5]


def log_axis(fig: go.Figure) -> None:
    fig.update_yaxes(type="log", tickvals=LOG_TICKS, ticktext=[f"{v:g}" for v in LOG_TICKS])


@st.cache_data(show_spinner=False)
def load(content: bytes, name: str):
    buf = io.BytesIO(content)
    buf.name = name
    return read_plate_file(buf)


def default_layout(wells, blanks):
    rows, cols = plate_dims(wells)
    grid = pd.DataFrame("", index=rows, columns=[str(c) for c in cols])
    for w in wells:
        grid.loc[w[0], w[1:]] = "blank" if w in blanks else w
    return grid


def read_layout_csv(src, wells) -> pd.DataFrame | None:
    """Read a plate-layout CSV (rows A, B, ... as index; columns 1, 2, ...) into the editor grid."""
    try:
        df = pd.read_csv(src, index_col=0, dtype=str).fillna("")
    except Exception:  # noqa: BLE001
        return None
    df.index = df.index.astype(str).str.strip().str.upper()
    df.columns = [str(c).strip() for c in df.columns]
    grid = default_layout(wells, [])
    for w in wells:
        if w[0] in df.index and w[1:] in df.columns:
            grid.loc[w[0], w[1:]] = str(df.loc[w[0], w[1:]]).strip()
    return grid


def layout_from_grid(grid: pd.DataFrame, wells) -> dict[str, str]:
    out = {}
    for w in wells:
        try:
            v = grid.loc[w[0], w[1:]]
        except KeyError:
            v = w
        v = "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip()
        out[w] = v
    return out


def to_excel(sheets: dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name[:31])
            ws = xw.sheets[name[:31]]
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:50])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 45)
            ws.freeze_panes = "B2"
    return buf.getvalue()


# ----------------------------------------------------------------------------
# sidebar: input + settings
# ----------------------------------------------------------------------------
st.sidebar.title("🧫 OD600 growth analyser")
up = st.sidebar.file_uploader(
    "Upload plate-reader export", type=["xlsx", "xls", "csv"],
    help="Tecan Spark/Infinite kinetic export, or any sheet with a 'Time' column and well columns (A1, A2 …).",
)
use_example = False
if up is None and EXAMPLE.exists():
    use_example = st.sidebar.toggle("Use example data", value=True)

if up is not None:
    content, fname = up.getvalue(), up.name
elif use_example:
    content, fname = EXAMPLE.read_bytes(), EXAMPLE.name
else:
    st.title("Yeast growth-curve analyser")
    st.info("Upload an OD600 time-course Excel file in the sidebar to start.")
    st.stop()

try:
    data = load(content, fname)
except Exception as e:  # noqa: BLE001
    st.error(f"Could not read **{fname}**: {e}")
    st.stop()

file_id = hashlib.md5(content).hexdigest()[:10]
od_raw = data.od
all_wells = sorted(od_raw.columns, key=well_sort_key)

st.sidebar.divider()
st.sidebar.subheader("Background")
blank_mode = st.sidebar.radio(
    "Blank correction", ["Blank wells (from layout)", "Constant value", "None"], index=0,
    help="Wells named 'blank' in the plate layout are averaged and subtracted.",
)
blank_const = 0.0
per_tp = True
if blank_mode == "Constant value":
    blank_const = st.sidebar.number_input("Blank OD", value=0.10, step=0.005, format="%.4f")
elif blank_mode.startswith("Blank wells"):
    per_tp = st.sidebar.toggle("Subtract at every time point", value=True,
                               help="Off: subtract the blanks' overall mean instead.")
smooth = st.sidebar.select_slider("Smoothing (rolling median, points)", options=[1, 3, 5, 7], value=1)

st.sidebar.subheader("Growth rate (µmax)")
window_h = st.sidebar.slider("Sliding-window width [h]", 0.5, 5.0, 1.5, 0.25,
                             help="ln(OD) is fitted with a straight line in this window; µmax is the steepest valid window.")
od_lo, od_hi = st.sidebar.slider("OD range used for fitting (blank-corrected)", 0.0, 2.5, (0.05, 1.0), 0.01,
                                 help="Exclude the noisy low-OD start and the non-linear high-OD range of the reader.")
r2_min = st.sidebar.slider("Minimum R² of window", 0.80, 1.0, 0.98, 0.005)
model = st.sidebar.selectbox("Also fit a growth model", ["None", "Gompertz", "Logistic"],
                             help="Zwietering modified Gompertz / logistic on ln(OD/OD₀).")

settings = Settings(
    blank_mode={"Blank wells (from layout)": "wells", "Constant value": "constant", "None": "none"}[blank_mode],
    blank_constant=blank_const, blank_per_timepoint=per_tp, smooth_points=smooth,
    window_h=window_h, od_min=od_lo, od_max=od_hi, r2_min=r2_min, model=model.lower(),
)

# ----------------------------------------------------------------------------
# header
# ----------------------------------------------------------------------------
st.title("Yeast growth-curve analyser")
meta = data.metadata
sub = " · ".join(str(x) for x in [fname, meta.get("Plate", ""), meta.get("Start Time", "")] if x)
st.caption(sub)

t = od_raw.index.values
dt_min = float(np.median(np.diff(t)) * 60) if len(t) > 1 else np.nan
c1, c2, c3, c4 = st.columns(4)
c1.metric("Wells", len(all_wells))
c2.metric("Time points", len(t))
c3.metric("Duration", f"{t.max() - t.min():.1f} h")
c4.metric("Read interval", f"{dt_min:.0f} min")
if data.temperature is not None and data.temperature.notna().any():
    st.caption(f"Temperature {data.temperature.mean():.1f} °C (range {data.temperature.min():.1f}–{data.temperature.max():.1f} °C)")

tab_layout, tab_plate, tab_curves, tab_well, tab_results, tab_qc = st.tabs(
    ["① Plate layout", "② Plate overview", "③ Compare samples", "④ Well detail", "⑤ Results & export", "Raw data & QC"]
)

# ----------------------------------------------------------------------------
# ① plate layout
# ----------------------------------------------------------------------------
with tab_layout:
    st.markdown(
        "Name each well. Wells with the **same name are treated as replicates**. "
        "Type **`blank`** for medium-only wells, and clear a cell to **exclude** that well."
    )
    key = f"layout_{file_id}"
    if key not in st.session_state:
        example_grid = None
        if EXAMPLE.exists() and EXAMPLE_LAYOUT.exists() \
                and hashlib.md5(EXAMPLE.read_bytes()).hexdigest()[:10] == file_id:
            example_grid = read_layout_csv(EXAMPLE_LAYOUT, all_wells)
        if example_grid is not None:
            st.session_state[key] = example_grid
            st.session_state[f"{key}_msg"] = (
                "Example layout loaded: G1–G4 = design groups. The two pSyn-GFP clones of each group "
                "share one name, so they are pooled as replicates. BY4741 and YDK901 are background controls.")
        else:
            st.session_state[key] = default_layout(all_wells, suggest_blanks(od_raw))
            sb = suggest_blanks(od_raw)
            if sb:
                st.session_state[f"{key}_msg"] = f"Auto-detected as blank (no growth): {', '.join(sb)}"
    if msg := st.session_state.get(f"{key}_msg"):
        st.info(msg)

    cA, cB = st.columns([3, 1])
    with cB:
        st.markdown("**Quick fill**")
        mode = st.radio("Replicates are…", ["each well separate", "same row", "same column"], key=f"qf_{file_id}")
        if st.button("Apply quick fill"):
            g = st.session_state[key].copy()
            for w in all_wells:
                if str(g.loc[w[0], w[1:]]).lower() == "blank":
                    continue
                g.loc[w[0], w[1:]] = {"each well separate": w, "same row": f"Row {w[0]}",
                                      "same column": f"Col {w[1:]}"}[mode]
            st.session_state[key] = g
            st.rerun()
        if st.button("Reset layout"):
            del st.session_state[key]
            st.rerun()
        st.markdown("**Save / load layout**")
        st.download_button("⬇️ Layout as CSV", st.session_state[key].to_csv().encode(),
                           file_name="plate_layout.csv", mime="text/csv")
        lay_up = st.file_uploader("Load layout CSV", type=["csv"], key=f"layup_{file_id}",
                                  label_visibility="collapsed")
        if lay_up is not None and st.session_state.get(f"{key}_loaded") != lay_up.file_id:
            g = read_layout_csv(lay_up, all_wells)
            if g is None:
                st.error("Could not read that layout file.")
            else:
                st.session_state[key] = g
                st.session_state[f"{key}_loaded"] = lay_up.file_id
                st.session_state.pop(f"{key}_msg", None)
                st.rerun()
    with cA:
        grid = st.data_editor(st.session_state[key], width="stretch", key=f"editor_{file_id}")

layout = layout_from_grid(grid, all_wells)
blank_wells = [w for w, v in layout.items() if v.lower() == "blank"]
sample_wells = [w for w, v in layout.items() if v and v.lower() != "blank"]
groups = list(dict.fromkeys(layout[w] for w in sample_wells))  # order of first appearance

if settings.blank_mode == "wells" and not blank_wells:
    st.warning("No wells are named `blank`, so no background is subtracted. "
               "Name medium-only wells `blank`, or choose a constant blank in the sidebar.")
if not sample_wells:
    st.error("No sample wells left - name at least one well in the plate layout.")
    st.stop()

bc = blank_correct(od_raw, blank_wells, settings)
results = analyse_plate(bc, settings, sample_wells)
results.insert(0, "Sample", [layout[w] for w in results.index])
summary = summarise_groups(results.drop(columns="Sample"), layout)

group_color = {g: PALETTE[i] if i < len(PALETTE) else NEUTRAL for i, g in enumerate(groups)}

with tab_layout:
    st.caption(f"{len(sample_wells)} sample wells in {len(groups)} sample group(s); "
               f"{len(blank_wells)} blank well(s); {len(all_wells) - len(sample_wells) - len(blank_wells)} excluded.")

# ----------------------------------------------------------------------------
# ② plate overview (small multiples)
# ----------------------------------------------------------------------------
with tab_plate:
    cc1, cc2 = st.columns([1, 3])
    log_plate = cc1.toggle("Log scale", value=False, key="logplate")
    show_raw = cc2.toggle("Show raw OD (not blank-corrected)", value=False)
    src = od_raw if show_raw else bc
    rows, cols = plate_dims(all_wells)
    titles = []
    for r in rows:
        for c in cols:
            w = f"{r}{c}"
            name = layout.get(w, "")
            label = "" if name == w else name[:14]
            if w not in all_wells:
                titles.append("")
            elif w in results.index and np.isfinite(results.loc[w, "Doubling time [min]"]):
                titles.append(f"<b>{w}</b> {label} · t<sub>d</sub> {results.loc[w, 'Doubling time [min]']:.0f} min")
            elif w in results.index:
                titles.append(f"<b>{w}</b> {label} · no fit")
            else:
                titles.append(f"<b>{w}</b> {name[:14] or '(excluded)'}")
    fig = make_subplots(rows=len(rows), cols=len(cols), shared_xaxes=True, shared_yaxes=True,
                        subplot_titles=titles, vertical_spacing=0.07, horizontal_spacing=0.02)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            w = f"{r}{c}"
            if w not in all_wells:
                continue
            y = src[w].clip(lower=1e-3) if log_plate else src[w]
            is_sample = w in sample_wells
            color = (group_color.get(layout.get(w), PALETTE[0]) if len(groups) <= 8 else PALETTE[0]) \
                if is_sample else NEUTRAL
            fig.add_trace(go.Scatter(
                x=src.index, y=y, mode="lines", line=dict(color=color, width=2, dash=None if is_sample else "dot"),
                name=w, showlegend=False,
                hovertemplate=f"{w} {layout.get(w, '')}<br>%{{x:.2f}} h<br>OD %{{y:.3f}}<extra></extra>",
            ), row=i + 1, col=j + 1)
            if is_sample and np.isfinite(results.loc[w, "Fit window start [h]"]) and not show_raw:
                a, b = results.loc[w, "Fit window start [h]"], results.loc[w, "Fit window end [h]"]
                fig.add_vrect(x0=a, x1=b, fillcolor=NEUTRAL, opacity=0.18, line_width=0,
                              row=i + 1, col=j + 1)
    fig.update_annotations(font_size=11)
    if log_plate:
        log_axis(fig)
    style(fig, height=170 * len(rows) + 60)
    fig.update_layout(title=dict(text=("Raw" if show_raw else "Blank-corrected") + " OD600 per well "
                                 "(grey band = window used for µmax)", font_size=14))
    st.plotly_chart(fig, width="stretch")

    # heat map of doubling time on the plate
    hm = pd.DataFrame(np.nan, index=rows, columns=cols)
    txt = pd.DataFrame("", index=rows, columns=cols)
    for w in sample_wells:
        v = results.loc[w, "Doubling time [min]"]
        hm.loc[w[0], int(w[1:])] = v
        txt.loc[w[0], int(w[1:])] = f"{v:.0f}" if np.isfinite(v) else "–"
    for w in blank_wells:
        txt.loc[w[0], int(w[1:])] = "blank"
    fh = go.Figure(go.Heatmap(
        z=hm.values, x=[str(c) for c in cols], y=rows, text=txt.values, texttemplate="%{text}",
        colorscale=[[0, "#cde2fb"], [1, "#0d4a96"]], colorbar=dict(title="min"),
        hovertemplate="%{y}%{x}: %{z:.1f} min<extra></extra>", xgap=3, ygap=3,
    ))
    fh.update_yaxes(autorange="reversed")
    style(fh, height=60 * len(rows) + 120, title=dict(text="Doubling time per well [min]", font_size=14))
    fh.update_xaxes(showgrid=False, side="top")
    fh.update_yaxes(showgrid=False)
    st.plotly_chart(fh, width="stretch")

# ----------------------------------------------------------------------------
# ③ compare samples
# ----------------------------------------------------------------------------
with tab_curves:
    default_sel = groups[:8]
    sel = st.multiselect("Samples to compare (max 8, colours stay with the sample)", groups,
                         default=default_sel, max_selections=8)
    k1, k2, k3 = st.columns(3)
    log_c = k1.toggle("Log scale", value=True, key="logcurves")
    show_reps = k2.toggle("Show individual replicates", value=False)
    show_band = k3.toggle("Mean ± SD band", value=True)

    fig = go.Figure()
    for g in sel:
        ws = [w for w in sample_wells if layout[w] == g]
        col = group_color[g]
        d = bc[ws].clip(lower=1e-3) if log_c else bc[ws]
        mean, sd = d.mean(axis=1), d.std(axis=1, ddof=1)
        if show_band and len(ws) > 1:
            lo = (mean - sd).clip(lower=1e-3) if log_c else mean - sd
            fig.add_trace(go.Scatter(x=list(d.index) + list(d.index[::-1]),
                                     y=list(mean + sd) + list(lo[::-1]), fill="toself",
                                     fillcolor=col, opacity=0.15, line=dict(width=0),
                                     hoverinfo="skip", showlegend=False, legendgroup=g))
        if show_reps:
            for w in ws:
                fig.add_trace(go.Scatter(x=d.index, y=d[w], mode="lines", line=dict(color=col, width=1),
                                         opacity=0.45, name=w, legendgroup=g, showlegend=False,
                                         hovertemplate=f"{w}: %{{y:.3f}}<extra></extra>"))
        fig.add_trace(go.Scatter(x=d.index, y=mean, mode="lines", line=dict(color=col, width=2.5),
                                 name=f"{g} (n={len(ws)})", legendgroup=g,
                                 hovertemplate=f"{g}: %{{y:.3f}}<extra></extra>"))
    if log_c:
        log_axis(fig)
    style(fig, height=480, hovermode="x unified",
          title=dict(text="Blank-corrected OD600 by sample (mean of replicates)", font_size=14))
    fig.update_xaxes(title="Time [h]")
    fig.update_yaxes(title="OD600" + (" (log)" if log_c else ""))
    st.plotly_chart(fig, width="stretch")

    metric = st.selectbox("Compare parameter", [
        "Doubling time [min]", "µmax [1/h]", "Lag time [h]", "OD max", "AUC [OD·h]",
    ] + [c for c in results.columns if c.endswith(("µmax [1/h]", "lag [h]")) and c not in ("µmax [1/h]",)])
    fd = go.Figure()
    rng = np.random.default_rng(1)
    for i, g in enumerate(sel):
        vals = results.loc[results["Sample"] == g, metric].dropna()
        if vals.empty:
            continue
        fd.add_trace(go.Scatter(
            x=vals.values, y=[g] * len(vals), mode="markers",
            marker=dict(color=group_color[g], size=9, opacity=0.7, line=dict(width=1, color="white")),
            customdata=vals.index, name=g, showlegend=False,
            hovertemplate="%{customdata}: %{x:.3g}<extra></extra>",
        ))
        if len(vals) > 1:
            fd.add_trace(go.Scatter(
                x=[vals.mean()], y=[g], mode="markers",
                marker=dict(symbol="line-ns", size=26, line=dict(width=3, color="#191919")),
                error_x=dict(type="data", array=[vals.std(ddof=1)], color="#191919", thickness=1.5, width=6),
                showlegend=False, hovertemplate=f"{g} mean %{{x:.3g}} ± {vals.std(ddof=1):.2g} SD<extra></extra>",
            ))
    style(fd, height=max(220, 52 * len(sel) + 110),
          title=dict(text=f"{metric} per replicate well (black bar = mean ± SD)", font_size=14))
    fd.update_yaxes(autorange="reversed", showgrid=False)
    fd.update_xaxes(title=metric)
    st.plotly_chart(fd, width="stretch")

# ----------------------------------------------------------------------------
# ④ well detail
# ----------------------------------------------------------------------------
with tab_well:
    w = st.selectbox("Well", sample_wells, format_func=lambda x: x if layout[x] == x else f"{x} - {layout[x]}")
    r = results.loc[w]
    m1, m2, m3, m4, m5 = st.columns(5)
    fmt = lambda v, f: (f.format(v) if pd.notna(v) and np.isfinite(v) else "–")  # noqa: E731
    m1.metric("µmax", fmt(r["µmax [1/h]"], "{:.3f} h⁻¹"))
    m2.metric("Doubling time", fmt(r["Doubling time [min]"], "{:.1f} min"))
    m3.metric("Lag time", fmt(r["Lag time [h]"], "{:.2f} h"))
    m4.metric("Max OD", fmt(r["OD max"], "{:.3f}"))
    m5.metric("Fit R²", fmt(r["Fit R²"], "{:.4f}"))
    if r["Flag"]:
        st.warning(r["Flag"])

    tw = bc.index.values.astype(float)
    y = bc[w].values.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        lny = np.log(y)
    col = group_color.get(layout[w], PALETTE[0])

    f1 = go.Figure()
    f1.add_hrect(y0=np.log(max(od_lo, 1e-4)), y1=np.log(od_hi), fillcolor="rgba(128,128,128,0.07)", line_width=0)
    f1.add_trace(go.Scatter(x=tw, y=lny, mode="markers", marker=dict(color=col, size=5),
                            name="ln(OD)", hovertemplate="%{x:.2f} h · ln OD %{y:.3f}<extra></extra>"))
    if np.isfinite(r["µmax [1/h]"]):
        a, b = r["Fit window start [h]"], r["Fit window end [h]"]
        f1.add_vrect(x0=a, x1=b, fillcolor=col, opacity=0.12, line_width=0,
                     annotation_text="µmax window", annotation_position="top left")
        tt = np.linspace(max(0, r["Lag time [h]"] if np.isfinite(r["Lag time [h]"]) else 0) - 0.5,
                         b + 2, 50)
        f1.add_trace(go.Scatter(x=tt, y=r["µmax [1/h]"] * tt + r["_intercept"], mode="lines",
                                line=dict(color="#191919", width=1.5, dash="dash"),
                                name=f"tangent µ = {r['µmax [1/h]']:.3f} h⁻¹", hoverinfo="skip"))
        if np.isfinite(r["Lag time [h]"]) and r["OD start"] > 0:
            f1.add_hline(y=np.log(r["OD start"]), line=dict(color=NEUTRAL, width=1, dash="dot"))
            f1.add_vline(x=r["Lag time [h]"], line=dict(color=NEUTRAL, width=1, dash="dot"),
                         annotation_text=f"lag {r['Lag time [h]']:.2f} h", annotation_position="bottom right")
    mdl = r.get("_model")
    if isinstance(mdl, dict) and r["OD start"] > 0:
        f = gompertz if settings.model == "gompertz" else logistic
        tt = np.linspace(tw.min(), tw.max(), 300)
        f1.add_trace(go.Scatter(x=tt, y=np.log(r["OD start"]) + f(tt, mdl["A"], mdl["mu"], mdl["lag"]),
                                mode="lines", line=dict(color=PALETTE[1] if col != PALETTE[1] else PALETTE[0], width=2),
                                name=f"{model} fit (µ={mdl['mu']:.3f}, λ={mdl['lag']:.2f} h)", hoverinfo="skip"))
    finite = lny[np.isfinite(lny)]
    if finite.size:
        f1.update_yaxes(range=[max(finite.min(), np.log(1e-3)) - 0.3, finite.max() + 0.3])
    style(f1, height=440, title=dict(text=f"{w}{'' if layout[w] == w else ' (' + layout[w] + ')'}: ln(OD600), blank-corrected; shaded band = OD fit range",
                                     font_size=14))
    f1.update_xaxes(title="Time [h]")
    f1.update_yaxes(title="ln(OD600)")
    st.plotly_chart(f1, width="stretch")

    rates = sliding_rates(tw, y, settings)
    f2 = go.Figure()
    f2.add_trace(go.Scatter(x=rates["t"], y=rates["mu"], mode="lines", line=dict(color=NEUTRAL, width=1.5),
                            name="all windows", hovertemplate="%{x:.2f} h · µ %{y:.3f} h⁻¹<extra></extra>"))
    vv = rates.where(rates["valid"])
    f2.add_trace(go.Scatter(x=vv["t"], y=vv["mu"], mode="lines", line=dict(color=col, width=2.5),
                            name="valid windows (OD range & R²)", hovertemplate="%{x:.2f} h · µ %{y:.3f} h⁻¹<extra></extra>"))
    if np.isfinite(r["µmax [1/h]"]):
        f2.add_trace(go.Scatter(x=[r["Time of µmax [h]"]], y=[r["µmax [1/h]"]], mode="markers",
                                marker=dict(color="#191919", size=10, symbol="diamond"), name="µmax"))
    style(f2, height=300, title=dict(text=f"Specific growth rate in a {window_h:g} h sliding window", font_size=14))
    f2.update_xaxes(title="Time [h]")
    f2.update_yaxes(title="µ [h⁻¹]")
    st.plotly_chart(f2, width="stretch")

# ----------------------------------------------------------------------------
# ⑤ results & export
# ----------------------------------------------------------------------------
public = results[[c for c in results.columns if not c.startswith("_")]]
with tab_results:
    st.subheader("Per sample (replicates pooled)")
    show_cols = [c for c in summary.columns if any(k in c for k in
                 ("n wells", "Doubling time", "µmax", "Lag time [h] mean", "Lag time [h] SD", "OD max mean"))]
    st.dataframe(summary[show_cols].round(3), width="stretch")
    st.subheader("Per well")
    st.dataframe(public.round(4), width="stretch", height=420)

    settings_df = pd.DataFrame({
        "Setting": ["File", "Blank correction", "Blank wells", "Blank per time point", "Smoothing (points)",
                    "Window width [h]", "OD fit range", "Min R²", "Model"],
        "Value": [fname, blank_mode, ", ".join(blank_wells) or "-", per_tp, smooth, window_h,
                  f"{od_lo}–{od_hi}", r2_min, model],
    }).set_index("Setting")
    xls = to_excel({
        "Summary by sample": summary, "Results per well": public,
        "Blank-corrected OD": bc.round(5), "Raw OD": od_raw,
        "Plate layout": grid, "Settings": settings_df,
        "Instrument metadata": pd.DataFrame(list(meta.items()), columns=["Key", "Value"]).set_index("Key"),
    })
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download full analysis (.xlsx)", xls,
                       file_name=f"{Path(fname).stem}_growth_analysis.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       type="primary", width="stretch")
    d2.download_button("⬇️ Per-well results (.csv)", public.to_csv().encode(),
                       file_name=f"{Path(fname).stem}_per_well.csv", mime="text/csv", width="stretch")

    with st.expander("How the parameters are calculated"):
        st.markdown(f"""
* **Blank correction** - the mean of the `blank` wells is subtracted {'at each time point' if per_tp else 'as one overall value'}.
* **µmax (maximum specific growth rate)** - ln(OD) is fitted with a straight line in a {window_h:g} h window that slides
  along the curve. Only windows whose blank-corrected OD lies within {od_lo}–{od_hi} and whose R² ≥ {r2_min} count;
  µmax is the steepest of them. Units: h⁻¹.
* **Doubling time** = ln 2 / µmax.
* **Lag time** - where the exponential tangent through the µmax window crosses the starting OD
  (median of the first 5 reads). Unreliable when the starting OD is close to the blank.
* **OD max / AUC** - highest blank-corrected OD, and area under the OD curve (trapezoid rule).
* **Gompertz / logistic** (optional) - Zwietering et al. (1990) modified models fitted to ln(OD/OD₀).
* Plate readers become non-linear above roughly OD 1 (short path length), so late-phase ODs are under-estimates
  of true cell density; keep the upper fit limit at or below the reader's linear range.
""")

# ----------------------------------------------------------------------------
# raw data & QC
# ----------------------------------------------------------------------------
with tab_qc:
    if data.temperature is not None and data.temperature.notna().any():
        ft = go.Figure(go.Scatter(x=data.temperature.index, y=data.temperature.values, mode="lines",
                                  line=dict(color=PALETTE[0], width=2),
                                  hovertemplate="%{x:.2f} h · %{y:.1f} °C<extra></extra>"))
        style(ft, height=240, title=dict(text="Chamber temperature [°C]", font_size=14))
        ft.update_xaxes(title="Time [h]")
        st.plotly_chart(ft, width="stretch")
    if blank_wells:
        fb = go.Figure()
        for w in blank_wells:
            fb.add_trace(go.Scatter(x=od_raw.index, y=od_raw[w], mode="lines", name=w,
                                    line=dict(color=NEUTRAL, width=1.5)))
        style(fb, height=240, title=dict(text="Raw OD of blank wells (should stay flat)", font_size=14))
        fb.update_xaxes(title="Time [h]")
        st.plotly_chart(fb, width="stretch")
    st.subheader("Raw OD600")
    st.dataframe(od_raw, width="stretch", height=320)
    st.subheader("Instrument metadata")
    st.dataframe(pd.DataFrame(list(meta.items()), columns=["Key", "Value"]).astype(str),
                 width="stretch", hide_index=True)
