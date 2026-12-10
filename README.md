# Yeast growth-curve analyser (OD600)

A Python web app (Streamlit) that reads a plate-reader OD600 time course from Excel
and calculates growth parameters for every well and every sample.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The browser opens at http://localhost:8501. Upload your `.xlsx` in the sidebar,
or leave "Use example data" switched on to see the bundled example
(`example_data/example_OD600_timecourse.xlsx`, a Tecan Spark export).

To share it with the lab, deploy the folder to Streamlit Community Cloud
(free, from a GitHub repo), or run it on a lab server with
`streamlit run app.py --server.address 0.0.0.0`.

## Input format

* **Tecan Spark / Infinite kinetic exports** are read directly: the app finds the
  `Cycle Nr. | Time [s] | Temp. [°C] | A1 | A2 …` block and the instrument metadata above it.
* **Any other Excel/CSV** works if it has one header row with a `Time` column
  (`Time [s]`, `Time [min]`, `Time [h]` or `hh:mm:ss`) and one column per well named `A1`, `A2`, … `H12`.
  Any plate size (6–384 wells) is supported.

## Workflow in the app

1. **Plate layout** – name the wells. Same name = replicates. `blank` = medium-only
   well (wells that don't grow are suggested automatically). Empty = excluded.
   "Quick fill" sets replicates by row or column.
2. **Plate overview** – every well as a small plot in plate order, plus a doubling-time heat map.
3. **Compare samples** – mean ± SD growth curves (log or linear), and any parameter per replicate.
4. **Well detail** – ln(OD) with the µmax window, the exponential tangent, the lag time
   and the optional Gompertz/logistic fit; plus the sliding growth rate over time.
5. **Results & export** – tables per sample and per well; download one Excel file with
   summary, per-well results, blank-corrected and raw OD, layout, settings and metadata.

## How the parameters are calculated

| Parameter | Method |
|---|---|
| Blank correction | mean of `blank` wells subtracted at each time point (or overall mean / constant) |
| µmax [h⁻¹] | steepest straight-line fit to ln(OD) in a sliding window (default 1.5 h), using only windows with blank-corrected OD 0.05–1.0 and R² ≥ 0.98 |
| Doubling time | ln 2 / µmax |
| Lag time | where the exponential tangent crosses the starting OD (median of first 5 reads) |
| OD max, AUC | maximum blank-corrected OD; area under the OD curve (trapezoid) |
| Gompertz / logistic (optional) | Zwietering et al. 1990 modified models fitted to ln(OD/OD₀) |

All thresholds can be changed in the sidebar. Plate-reader OD becomes non-linear
above about OD 1, so keep the upper fit limit inside your reader's linear range.

## Files

* `app.py` – the web interface
* `growth.py` – parsing and analysis; usable on its own in scripts or notebooks:

```python
from growth import read_plate_file, blank_correct, analyse_plate, Settings
data = read_plate_file("run.xlsx")
s = Settings()
bc = blank_correct(data.od, ["B6"], s)
results = analyse_plate(bc, s, [w for w in bc.columns if w != "B6"])
```
