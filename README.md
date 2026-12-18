# Do higher rideshare bills change whether passengers tip?

Daqian Chen, ECON 5200, final project

Repository: [DaqianChen66/econ5200-final](https://github.com/DaqianChen66/econ5200-final)

This project studies how the pre-tip rideshare bill affects the probability of a
positive recorded tip. The January 6, 2026 Chicago congestion-zone expansion
provides an instrument for bill amount. The analysis covers completed local
rides and allows the estimated price effect to have either sign.

## Final deliverables

- [Executive summary and technical report (PDF)](Executive_Summary_and_Technical_Report.pdf)
- [Final analysis notebook](Final_Analysis.ipynb)
- [Streamlit dashboard](https://econ5200-final-jwyesq9bmnmguimpgd8hje.streamlit.app/)
- [Five-minute video](https://youtu.be/ZjwaJ0X98rY)
- [AI methodology appendix (PDF)](AI_Methodology_Appendix.pdf)
- [AI methodology appendix (Markdown)](AI_Methodology_Appendix.md)

## Peer Q&A

- [Question on pitcher selection](https://github.com/Zach-Kaplan44/econ5200-mlb-sticky-stuff-crackdown/issues/4)
- [Question on the milk drinks placebo](https://github.com/clark-julia/econ5200-final-project/issues/2)
- [Response on fee presentation and tipping](https://github.com/DaqianChen66/econ5200-final/issues/1)
- [Response on comparison-area bill declines](https://github.com/DaqianChen66/econ5200-final/issues/2)

## Files

| File | Contents |
| --- | --- |
| `README.md` | Study overview, data dictionary and running instructions |
| `trips_clean.csv` | Cleaned observations for both milestones |
| `Milestone1_Proposal.pdf` | Research proposal |
| `Milestone1_EDA.ipynb` | Descriptive analysis and first-stage feasibility tests |
| `Milestone2_Analysis.ipynb` | IV estimates, robustness, identification threats and Part 5 export |
| `Final_Analysis.ipynb` | Final analysis, peer Q&A checks and executive summary |
| `Executive_Summary_and_Technical_Report.pdf` | Executive summary and technical report |
| `AI_Methodology_Appendix.pdf` | Four P.R.I.M.E. entries |
| `AI_Methodology_Appendix.md` | Text version of the AI appendix |
| `src/analysis.py` | Reusable estimation functions and command-line analysis |
| `results.json` | Numerical results written by the analysis and read by the app |
| `app.py` | Streamlit what-if prototype; reads results without fitting models |
| `requirements.txt` | Python dependencies |

Keep the project files in the layout shown above, including the `src`
directory. The notebooks retain their tables and figures; `results.json` is also
written as a real file for the dashboard. Unrelated local documents are not
submission inputs.

## Design and findings

- **D:** `fare + additional_charges`, the recorded bill before tips, in dollars.
- **Y:** `1(tip > 0)`. Zero recorded tips remain in the sample.
- **Z:** `NewArea * post`, where post begins on January 6, 2026.
- **Controls:** ordered origin-destination tract, date and hour-of-week fixed effects.
- **Primary sample:** 16,395 completed nonshared trips over 84 dates and 284 routes,
  using 42 days on each side of the policy date and pickup hours 07:00 to 20:59
  in Chicago local time.

Nine new-area and eight control tracts qualify. `NewArea=1` contains 14,526 trips
over both periods; controls contain 1,869. `Z=1` identifies 6,903 post-policy
eligible trips, while `Z=0` contains 9,492 trips.

The adjusted first stage is **+$1.152**, with date-cluster SE **$0.187**,
conventional **F = 31.88** and partial R-squared **0.0020**. The IV estimate is
**+3.467 percentage points per $1**, with date-cluster SE **2.072 percentage points**
and 95% interval **[-0.654, 7.589]**. Relevance has statistical support; overall
causal feasibility remains **INCONCLUSIVE**.

Raw mean bills rise about $0.107 in the new-area group and fall $1.009 in controls.
The first stage therefore measures a relative change. Incremental fixed-effect
specifications produce IV estimates from about 0.55 to 3.47 percentage points per
$1, with all four date-cluster intervals containing zero. Much of the change
occurs when route effects are introduced. Restricting the sample to routes
observed before and after policy retains 16,358 trips on 269 routes. Its IV
estimate is **3.464 percentage points per $1**, with 95% interval
**[-0.656, 7.584]**. This uses observed route persistence, so rider and trip
selection remain concerns.

Milestone 2 reports alternative windows, transition exclusions, night and
false-date placebos, pretrends, tract omissions and composition diagnostics.
Inference includes date and spatial clustering, daily-score HAC, wild bootstrap
and AR-type weak-IV intervals. Date clustering permits same-day shared shocks
but assumes independent date scores. Other methods impose different dependence
restrictions. The 17 origin clusters range from 102 to 3,450 trips; none of the
reported methods guarantees coverage under arbitrary spatial and serial
dependence. All specifications are retained.

The IV coefficient summarizes the local response to instrument-induced bill
variation. Fee salience, rider selection, local pricing shocks and spillovers
could violate its assumptions. A positive non-price Z-Y association of 3.993
percentage points would erase the point estimate. The 1.369% equal-strength
robustness value concerns the reduced-form numerator under a stated linear
confounding model. These calculations require substantive calibration; evidence
about fee displays and recommended tips is unavailable. The proposal's
provisional 1-percentage-point decision threshold cannot be established from the
current imprecise estimate.

## Reproduce the analysis

Use Python 3.12. From the directory containing this README, install dependencies:

```bash
python -m pip install -r requirements.txt
```

The single command that reproduces **`results.json`** is:

```bash
python -m src.analysis
```

The command reads `trips_clean.csv`, runs the IV analysis and its checks, and writes
`results.json`. It needs no API token or data download. The JSON stores the
estimate and SE in probability units per dollar, along with the exported
date-cluster confidence interval, sample size, diagnostics and assumptions.
Multiply probability units by 100 to obtain percentage points.

Alternatively, open `Milestone2_Analysis.ipynb` in Jupyter or VS Code, select the
same Python environment, and choose **Run All**. Its **Part 5: The Streamlit
Dashboard** writes `results.json` for the app. The functions it imports are in
`src/analysis.py`; keep that module with the project. Milestone 2 does not require
running Milestone 1 first.

### Google Colab

Open the notebook and select **Runtime > Run all**. Upload `trips_clean.csv` when
prompted. For Milestone 2, also upload `analysis.py` from the `src` directory when
the module-upload prompt appears. The notebook places it under `src/` in the
runtime. Opening a notebook from Drive or GitHub does not automatically copy its
CSV or analysis module into the runtime. A reset runtime may need these files
again. Milestone 1 uses the CSV only.

Part 5 writes `results.json` into the Colab working directory. Download the JSON
from Colab's Files panel if you ran the analysis there, then include it with the
app in the repository. See [Colab's file-upload example](https://colab.research.google.com/notebooks/io.ipynb).

### Local notebook paths

Launch the notebook from the project directory. If the interface starts elsewhere,
set `DATA_FILE` in its first cell to your actual CSV path, for example:

```python
DATA_FILE = Path(r"C:\path\to\trips_clean.csv")
```

Keep `src/analysis.py` available to Milestone 2 as well. Running the command-line
analysis from the project directory is the simplest way to reproduce the JSON.

## Run the Streamlit prototype

After generating `results.json`, run:

```bash
python -m streamlit run app.py
```

The app reads `results.json` next to `app.py`; it does not load the trip data or fit
a model. Its what-if inputs are a proposed dollar change in the pre-tip bill and
the number of rides affected. It scales the exported local IV coefficient and
confidence interval to show:

- the change in positive recorded-tip probability, in percentage points;
- the expected additional rides with positive recorded tips, with its interval.

For a **$1** increase affecting **1,000 rides**, the conditional point estimate is
about **34.67 additional positive recorded-tip rides**, with date-cluster 95%
interval about **[-6.54, 75.89]**. This is an expected change, not an observed
count. Negative interval endpoints are retained. The calculations use the
exported confidence interval rather than substituting a new normal approximation.

The scenario assumes a constant local slope. A binary instrument does not
identify the complete price-response curve. The average first-stage bill shift
is $1.152; this is a reference scale, not proof that all smaller changes are
identified. Larger changes are additional extrapolation. The app reports the
inconclusive result and identification limits rather than presenting a permanent
pricing recommendation. It does not estimate cash tips, tip amounts or earnings.

For submission, include `app.py`, `results.json`, `requirements.txt` and
`src/analysis.py` in the repository as well as the notebooks and data.
The submitted repository must contain the JSON file itself. Local launch and
public deployment are separate steps.

## Data dictionary

`trips_clean.csv` is UTF-8, with one header row and no saved index. It contains
33,293 unique geographically classifiable reports from November 11, 2025 through
March 2, 2026. Money is USD, distance is miles and duration is minutes. Read tract
identifiers as strings.

Use **`analysis_sample == 1`** for bill and tipping regressions. These 32,600
nonshared trips have valid observed amounts, positive distance and duration, and
constructed analysis variables. The analysis selects dates and hours from this
cleaned base. The remaining 693 rows have `analysis_sample == 0` and support the
sharing diagnostic. They include shared requests and reports without valid
amounts. Their bill, tip, distance and duration fields are blank and never enter
bill or tipping regressions. The sharing diagnostic uses 16,756 classifiable
reports within the primary dates and hours.

| Column | Definition |
| --- | --- |
| `trip_id` | Unique public trip identifier |
| `pickup` | Chicago local pickup timestamp, rounded to 15 minutes |
| `pickup_census_tract` | Pickup 2010 Census tract identifier |
| `dropoff_census_tract` | Dropoff 2010 Census tract identifier |
| `analysis_sample` | 1 for the valid nonshared analysis base; 0 for diagnostic-only rows |
| `shared_request` | 1 if sharing was authorized, whether or not a match occurred |
| `fare` | Published fare, rounded to nearest $2.50 |
| `additional_charges` | Published taxes, fees and other charges |
| `tip` | Published tip, rounded to nearest $1; excludes cash tips |
| `trip_total` | Published total used in validity screening |
| `trip_miles` | Published trip distance |
| `duration_min` | Published trip seconds divided by 60 |
| `D` | `fare + additional_charges` |
| `Y` | `1(tip > 0)` |
| `NewArea` | 1 if either endpoint is in a qualifying new-area tract |
| `post` | 1 on or after January 6, 2026 |
| `Z` | `NewArea * post` |
| `day` | Calendar days relative to January 6, 2026 |
| `hour` | Pickup hour, 0-23 |
| `how` | Hour of week: Monday = 0, then day-of-week times 24 plus hour |
| `weekend` | 1 for Saturday or Sunday |
| `date` | Local pickup date, YYYY-MM-DD |
| `route` | Ordered pickup and dropoff tracts, joined by an underscore |

Within the daytime sample, Z represents intended policy eligibility. Night and
false-date interactions are diagnostic placebos. Because tips are rounded and
cash tips are absent, Y measures positive recorded tips. Company, rider and
driver identities and canceled requests are unavailable; the data cannot isolate
Uber trips or follow the same riders.

## Cleaning and sources

Both endpoint tract polygons had to fit wholly within one of two study
rectangles: new-area longitude [-87.660, -87.635], latitude [41.940, 41.974];
control longitude [-87.700, -87.676], same latitude. The resulting nine new-area
and eight control tracts form a conservative local subset. Hidden and
boundary-crossing tracts were excluded. The analysis records the tract lookup
and historical attrition audit.

Cleaning retained nonshared requests, positive distance and duration,
nonnegative observed fare and tip, positive D and trip total, and total at least
as large as the tip. Zero tips were retained. There was no outlier trimming or
requirement to have paid the expected surcharge.

| Step | Remaining observations |
| --- | ---: |
| Broad-box downloaded records | 546,509 |
| Both endpoint tracts unambiguous | 33,293 |
| Nonshared requests | 32,752 |
| Positive distance and duration | 32,746 |
| Valid charge records | 32,600 |
| Primary 84-day window | 25,590 |
| Primary daytime hours | 16,395 |

Sources:

- [Chicago public trip data](https://data.cityofchicago.org/resource/6dvr-xwnh.json)
  and [official field metadata](https://data.cityofchicago.org/api/views/6dvr-xwnh.json).
- [BACP implementation notice](https://www.chicago.gov/city/en/depts/bacp/provdrs/vehic/svcs/tnp.html).
- [Adopted ordinance, PDF pages 18-21](https://chicityclerk.s3.us-west-2.amazonaws.com/s3fs-public-1/reports/2025_12_18%20Journal%20of%20the%20Proceedings.pdf).
- [Official 2010 tract polygons](https://data.cityofchicago.org/resource/74p9-q2aq.json).

CSV SHA256: `787286c9fe03b35f117dc29f497fddc80380b0aebb4318bb02c06bac6378c6b5`.
The geographic input snapshot SHA256 was
`f27fc18a536a417325fd1d669961b64cddbc8ee8f10639bde89d9fbd596fa79d`.

## Reproducibility

The analysis includes independent numerical checks of the IV implementation and
retains the primary estimate and unsuccessful specifications. The command above
recreates the exported results from the cleaned observations. It does not redo
the original download, polygon classification or excluded broad-box records;
those steps require the acquisition archive. Reproducible computation and
credible causal identification remain separate requirements.

The app's outputs are arithmetic transformations of the exported estimate and
interval. Running the app cannot establish exclusion or resolve the disagreement
between dependence assumptions.
