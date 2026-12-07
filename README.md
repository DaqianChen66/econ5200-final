# Do higher rideshare bills change whether passengers tip?

Daqian Chen | ECON 5200 | December 6, 2026

Repository: [DaqianChen66/econ5200-final](https://github.com/DaqianChen66/econ5200-final)

## Five files

| File | Contents |
| --- | --- |
| `README.md` | Research question, data dictionary, instructions and replication check |
| `trips_clean.csv` | Cleaned observations for both milestones |
| `Milestone1_Proposal.pdf` | Preserved Milestone 1 proposal |
| `Milestone1_EDA.ipynb` | Descriptive analysis and all first-stage feasibility specifications |
| `Milestone2_Analysis.ipynb` | IV / 2SLS, uncertainty, robustness, sensitivity and a separate threats section |

Keep these five files in the same directory. Both notebooks read the CSV directly.
Each estimation or robustness cell includes its method, its call on the data,
and its displayed results. A single preparation cell defines shared fixed-effect
and uncertainty routines. There is no encoded dataset, injected source, external helper
module, API token or parent-project dependency. Tables, figures and numerical
summaries remain inside the executed notebooks. Running them creates no additional
project files. Notebook interfaces may create their own temporary checkpoints.

## Research question and design

The research target is the effect of the **pre-tip rideshare bill amount** on the
probability of a **positive recorded tip**. The January 6, 2026 Chicago congestion
zone expansion is an instrument for price, not the research outcome.

- D = `fare + additional_charges`, in dollars, excluding tips.
- Y = `1(tip > 0)`. Zero recorded tips are retained.
- Z = `NewArea * post`.
- Controls: ordered origin–destination tract, date and hour-of-week fixed effects.
- Primary sample: 16,395 completed nonshared trips, 84 dates, 284 routes, nine
  new-area and eight control tracts; 42 days on each side of the policy date and
  07:00 <= pickup hour < 21:00, Chicago local time.
- IV / 2SLS estimates a local linear summary over instrument-driven bill variation.
  A single binary instrument does not identify an unrestricted nonlinear curve.

The primary first stage is **+$1.152**, conventional **F = 31.88**, partial
R-squared **0.0020**. The conditional IV estimate is **+3.47 percentage points per
$1**, date-cluster 95% interval **[-0.65, 7.59]**. The interval includes zero.
Relevance passes its screen; overall causal feasibility is **INCONCLUSIVE**.

Milestone 2 retains alternative windows, transition exclusions, night and
false-date placebos, pretrend tests, tract omissions, composition diagnostics,
date/spatial clustering, daily-score HAC, wild bootstrap, AR-type weak-IV
intervals and conditional sensitivity bounds. Weak and unsuccessful results are
retained. No specification is chosen by its highest F-statistic. The Milestone 1
proposal is a historical document; the later analysis is in Milestone 2.

## Run the notebooks

The tested environment is Python 3.12. Install these versions in your Python
environment or notebook kernel:

```bash
python -m pip install numpy==2.5.5 pandas==3.1.2 scipy==1.18.1 statsmodels==0.15.0 matplotlib==3.11.2 nbformat==5.11.1 ipykernel==7.4.0
```

Open either notebook in VS Code, Jupyter or another notebook interface, select that
environment, and choose **Run All**. The working directory must contain the five
files. Each notebook can run independently; Milestone 2 does not require running
Milestone 1 first. Function definitions prepare a calculation; the following calls
perform it. Each actual estimation/check cell displays a table, figure or numerical summary.

### Google Colab

1. Open `Milestone1_EDA.ipynb` or `Milestone2_Analysis.ipynb` in Colab.
2. Choose **Runtime > Run all**. If the CSV is missing, the first cell displays a
   file picker. Select the supplied `trips_clean.csv` from your computer.
3. Wait for the remaining cells to finish. Tables and figures appear in the notebook.

Opening the notebook from your computer, Drive or GitHub does not automatically
place its CSV in the runtime. The CSV must be uploaded separately. A new or reset
runtime may require uploading it again. There is no need to upload another
filesystem copy of the notebook itself. The proposal and README are not runtime inputs.

To fix the earlier FileNotFoundError in an already-open older notebook, add and run
this cell **above** its first code cell, choose `trips_clean.csv`, then Run All:

```python
from google.colab import files
files.upload()
```

The updated notebooks perform this upload step automatically when needed.
See [Colab's official file-upload example](https://colab.research.google.com/notebooks/io.ipynb).

### Local Jupyter or VS Code

Keep the CSV and notebooks together and launch your notebook from that directory.
The first cell prints the resolved CSV path. If your interface starts elsewhere,
set `DATA_FILE` in the first cell to the full CSV path. On this Windows computer:

```python
DATA_FILE = Path(r"D:\homework\econ\新建文件夹\homework\trips_clean.csv")
```

That Windows path applies only to this computer. In Colab use the upload picker.

## One cleaned CSV

`trips_clean.csv` is UTF-8, with one header row and no index column. It contains
33,293 unique geographically classifiable reports, November 11, 2025–March 2,
2026. Read tract IDs as strings. Money is USD, distance miles, duration minutes.

**Use `analysis_sample == 1` for all bill/tipping regressions.** These 32,600
nonshared orders have observed, valid transaction amounts, positive distance and
duration, and all analysis variables already constructed. The notebooks only
select the prespecified dates/hours; they do not repeat raw-data cleaning.

The other 693 rows have `analysis_sample == 0`. They preserve the earlier
sharing-composition diagnostic, which uses all geographically classified reports,
including shared requests and reports without valid transaction amounts. Their
bill, tip, distance and duration fields are intentionally blank and are never
used in bill/tipping regressions. Blanks are not imputed zeros. This keeps the
original diagnostic population without requiring a second data file.

| Column | Definition |
| --- | --- |
| `trip_id` | Unique public trip identifier |
| `pickup` | Source timestamp, Chicago local time, rounded to 15 minutes |
| `pickup_census_tract`, `dropoff_census_tract` | 2010 Census tract identifiers |
| `analysis_sample` | 1 = valid nonshared analysis observation; 0 = diagnostic only |
| `shared_request` | 1 if sharing authorized, not necessarily matched |
| `fare` | Published fare, rounded to nearest $2.50 |
| `additional_charges` | Published taxes, fees and other charges |
| `tip` | Published tip, rounded to nearest $1; cash tips absent |
| `trip_total` | Published total, used in earlier validity screening |
| `trip_miles`, `duration_min` | Distance and published trip seconds divided by 60 |
| `D`, `Y` | Pre-tip bill and positive recorded tip indicator, defined above |
| `NewArea` | 1 if either endpoint lies in a qualifying new-area tract |
| `post`, `Z` | On/after January 6, 2026; and NewArea × post |
| `day` | Local calendar days relative to January 6, 2026 |
| `hour` | Pickup hour, 0–23 |
| `how` | Hour of week: Monday = 0, then day_of_week × 24 + hour |
| `weekend` | 1 for Saturday or Sunday |
| `date` | Local pickup date, YYYY-MM-DD |
| `route` | Ordered pickup tract + underscore + dropoff tract |

The stored Z is the geography/post interaction. Only within the daytime sample
does it represent the intended fee eligibility. Night/fake-date interactions are
diagnostic placebos, not claims that night trips legally owe the surcharge.
Positive recorded tips differ from all actual tips because of rounding and cash.
Company, rider and driver identities and canceled requests are unavailable, so
these are not Uber-only data and completed-ride selection remains a threat.

## Cleaning and sources

Both endpoint tract polygons had to fit wholly within a prespecified rectangle:
new-area longitude [-87.660, -87.635], latitude [41.940, 41.974]; control longitude
[-87.700, -87.676], same latitude. Nine new-area and eight control tracts qualify.
This is a conservative local subset. Hidden or boundary-crossing tracts were
excluded, not assigned from centroid coordinates. The lookup appears in each
notebook alongside the historical audit.

Earlier cleaning retained nonshared requests, positive distance and duration,
nonnegative observed fare/tip, positive D and trip total, and total at least as
large as tip. There was no positive-tip selection, outlier trimming or filter
requiring payment of the expected surcharge.

| Historical step | Remaining |
| --- | ---: |
| Broad-box downloaded records | 546,509 |
| Both endpoint tracts unambiguous | 33,293 |
| Nonshared requests | 32,752 |
| Positive distance/duration | 32,746 |
| Valid charge records: analysis_sample = 1 | 32,600 |
| Primary 84-day window | 25,590 |
| Primary daytime hours | 16,395 |

The sharing diagnostic uses 16,756 reports in the primary dates/hours, before
nonshared and transaction-validity restrictions.

Sources:

- [Chicago public trip data](https://data.cityofchicago.org/resource/6dvr-xwnh.json)
  and [official field metadata](https://data.cityofchicago.org/api/views/6dvr-xwnh.json).
- [BACP implementation notice](https://www.chicago.gov/city/en/depts/bacp/provdrs/vehic/svcs/tnp.html).
- [Adopted ordinance, PDF pages 18–21](https://chicityclerk.s3.us-west-2.amazonaws.com/s3fs-public-1/reports/2025_12_18%20Journal%20of%20the%20Proceedings.pdf).
- [Official 2010 tract polygons](https://data.cityofchicago.org/resource/74p9-q2aq.json).

CSV SHA256: `787286c9fe03b35f117dc29f497fddc80380b0aebb4318bb02c06bac6378c6b5`.
The original geographic snapshot SHA256 was
`f27fc18a536a417325fd1d669961b64cddbc8ee8f10639bde89d9fbd596fa79d`.

## Replication check

**PASS (December 6, 2026):** both notebooks ran in fresh kernels using an isolated
Python 3.12.16 environment, with PYTHONPATH empty and user-site packages disabled. All 18 earlier numerical tables and four JSON summaries matched the original
research outputs (relative tolerance 1e-8, absolute tolerance 1e-10), without shipping
or regenerating separate result files. Exactly five files remained after execution. The proposal PDF is unchanged.

This package reproduces analysis from the frozen cleaned observations. It does
not redo the original download or polygon classification, and it does not include
the earlier excluded broad-box records. Those historical losses are documented,
not independently rederived from this CSV. Computational reproducibility does not
validate the exclusion restriction or establish a causal tipping effect.

Colab loading fix verified: both notebooks also ran with only the CSV present in
the kernel working directory, without a filesystem copy of either notebook. All
18 tables and four numerical summaries still matched. The Colab upload branch
was tested with a simulated upload; the local missing-file and existing-file
branches also passed. No live Colab browser session was used for these checks.
