"""Estimation and diagnostics for the Chicago bill and tipping study."""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import t, norm, f
from statsmodels.stats.sandwich_covariance import S_hac_simple

MODES = ["date", "origin", "date_origin", "date_origin_destination", "HAC3", "HAC7", "HC1"]

STUDY_METADATA = {
    "raw_filtered_records": 546509,
    "upstream_geographic_rows": 33293,
    "research_question": "How does the pre-tip rideshare bill amount affect the probability of a positive recorded tip?",
    "instrument_role": "The surcharge expansion supplies excluded price variation for IV identification; the target is the bill-price effect.",
    "audit": {
        "attrition": [
            {
                "step": "timestamps_observed",
                "before": 546509,
                "excluded": 0,
                "remaining": 546509,
            },
            {
                "step": "unambiguous_both_endpoint_tracts",
                "before": 546509,
                "excluded": 513216,
                "remaining": 33293,
            },
            {"step": "nonshared_request", "before": 33293, "excluded": 541, "remaining": 32752},
            {
                "step": "positive_distance_duration",
                "before": 32752,
                "excluded": 6,
                "remaining": 32746,
            },
            {
                "step": "valid_charge_records",
                "before": 32746,
                "excluded": 146,
                "remaining": 32600,
            },
            {
                "step": "primary_84day_window",
                "before": 32600,
                "excluded": 7010,
                "remaining": 25590,
            },
            {
                "step": "safe_daytime_hours_7_to_21",
                "before": 25590,
                "excluded": 9195,
                "remaining": 16395,
            },
        ],
        "missing_pickup_tract": 144121,
    },
    "tract_lookup": {
        "17031031501": "new",
        "17031031502": "new",
        "17031832100": "new",
        "17031061901": "new",
        "17031832000": "new",
        "17031061100": "new",
        "17031061800": "new",
        "17031032100": "new",
        "17031050500": "control",
        "17031050800": "control",
        "17031040800": "control",
        "17031050200": "control",
        "17031050300": "control",
        "17031050900": "control",
        "17031040600": "control",
        "17031040900": "control",
        "17031061000": "new",
    },
}

INPUT_SHA256 = "787286c9fe03b35f117dc29f497fddc80380b0aebb4318bb02c06bac6378c6b5"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_data(data_file):
    """Read the frozen cleaned data and return the documented analysis populations."""
    path = Path(data_file)
    if hashlib.sha256(path.read_bytes()).hexdigest() != INPUT_SHA256:
        raise ValueError("trips_clean.csv does not match the frozen study input.")
    trips = pd.read_csv(
        path,
        dtype={"pickup_census_tract": "string", "dropoff_census_tract": "string"},
        parse_dates=["pickup"],
    )
    valid_trips = trips.loc[trips.analysis_sample.eq(1)].copy()
    assert len(trips) == 33293 and len(valid_trips) == 32600
    assert not trips.trip_id.duplicated().any() and not valid_trips.isna().any().any()
    np.testing.assert_allclose(valid_trips.D, valid_trips.fare + valid_trips.additional_charges)
    np.testing.assert_array_equal(valid_trips.Y, valid_trips.tip.gt(0).astype(int))
    np.testing.assert_array_equal(valid_trips.Z, valid_trips.NewArea * valid_trips.post)
    main_trips = valid_trips.loc[
        valid_trips.day.between(-42, 41) & valid_trips.hour.between(7, 20)
    ].copy()
    assert len(main_trips) == 16395
    return trips, valid_trips, main_trips


def residualize(A, groups, tol=1e-10, maxiter=10000):
    """Remove the same fixed effects from each supplied variable by alternating demeaning."""
    out = np.array(A, dtype=float, copy=True)
    if out.ndim == 1:
        out = out[:, None]
    counts = [np.bincount(g) for g in groups]
    for iteration in range(maxiter):
        previous = out.copy()
        for g, c in zip(groups, counts):
            for j in range(out.shape[1]):
                out[:, j] -= (np.bincount(g, weights=out[:, j]) / c)[g]
        if np.max(np.abs(out - previous)) < tol:
            return out, iteration + 1
    raise RuntimeError("Fixed effects did not converge")


def codes(data):
    return [pd.factorize(data[c], sort=True)[0] for c in ["route", "date", "how"]]


def fe_rank(groups):
    """Count independent fixed-effect columns, allowing for redundant/nested categories."""
    n = len(groups[0])
    mats = [
        sparse.csr_matrix((np.ones(n), (np.arange(n), g)), shape=(n, int(g.max() + 1)))
        for g in groups
    ]
    W = sparse.hstack(mats, format="csr")
    G = (W.T @ W).toarray()
    s = np.sqrt(np.diag(G))
    return int(np.linalg.matrix_rank(G / s[:, None] / s[None, :], tol=1e-10))


def score_cov(scores, data, df, mode):
    """Unnormalized score meat and reference df. CR1 counts the full FE rank."""
    S = np.asarray(scores, float)
    if S.ndim == 1:
        S = S[:, None]
    n = len(data)
    if mode == "HC1":
        return n / df * (S.T @ S), df
    if mode.startswith("HAC"):
        lag = int(mode[3:])
        table = pd.DataFrame(S, index=pd.to_datetime(data.date))
        daily = (
            table.groupby(level=0)
            .sum()
            .reindex(pd.date_range(data.date.min(), data.date.max()), fill_value=0)
        )
        return S_hac_simple(daily.to_numpy(), nlags=lag), np.inf
    dimensions = {
        "date": ["date"],
        "origin": ["pickup_census_tract"],
        "date_origin": ["date", "pickup_census_tract"],
        "date_origin_destination": ["date", "pickup_census_tract", "dropoff_census_tract"],
    }[mode]
    V = np.zeros((S.shape[1], S.shape[1]))
    marginal = []
    for order in range(1, len(dimensions) + 1):
        for cols in itertools.combinations(dimensions, order):
            key = (
                data[cols[0]] if len(cols) == 1 else pd.MultiIndex.from_frame(data[list(cols)])
            )
            ids = pd.factorize(key)[0]
            g = int(ids.max() + 1)
            if g < 2:
                raise ValueError("At least two clusters required")
            totals = np.zeros((g, S.shape[1]))
            np.add.at(totals, ids, S)
            V += (-1) ** (order + 1) * g / (g - 1) * (n - 1) / df * (totals.T @ totals)
            if order == 1:
                marginal.append(g)
    return V, min(marginal) - 1


def critical(df):
    return float(norm.ppf(0.975) if np.isinf(df) else t.ppf(0.975, df))


def inference(coef, z, u, denominator, data, df):
    rows = []
    for mode in MODES:
        V, refdf = score_cov(z * u, data, df, mode)
        variance = float(V[0, 0] / denominator**2)
        se = float(np.sqrt(variance)) if variance >= 0 else np.nan
        stat = coef / se if se > 0 else np.nan
        p = (
            float(2 * (norm.sf(abs(stat)) if np.isinf(refdf) else t.sf(abs(stat), refdf)))
            if np.isfinite(stat)
            else np.nan
        )
        c = critical(refdf)
        rows.append(
            dict(
                covariance=mode,
                se=se,
                ci_low=coef - c * se,
                ci_high=coef + c * se,
                p_value=p,
                reference_df=None if np.isinf(refdf) else int(refdf),
                covariance_nonpositive=variance < 0,
            )
        )
    return pd.DataFrame(rows)


def solve_ar(rho, pi, V, reference_df):
    """Invert (rho-b*pi)^2 <= critical^2 Var(rho-b*pi), with no grid truncation."""
    c = critical(reference_df) ** 2
    a = float(pi * pi - c * V[1, 1])
    b = float(-2 * rho * pi + 2 * c * V[0, 1])
    d = float(rho * rho - c * V[0, 0])
    tol = 1e-12 * max(1, abs(a), abs(b), abs(d))
    if abs(a) < tol:
        if abs(b) < tol:
            intervals = [[None, None]] if d <= tol else []
        else:
            root = -d / b
            intervals = [[None, root]] if b > 0 else [[root, None]]
    else:
        disc = b * b - 4 * a * d
        if disc < -tol:
            intervals = [] if a > 0 else [[None, None]]
        else:
            root = np.sqrt(max(0.0, disc))
            lo, hi = sorted([(-b - root) / (2 * a), (-b + root) / (2 * a)])
            intervals = (
                [[float(lo), float(hi)]] if a > 0 else [[None, float(lo)], [float(hi), None]]
            )

    def endpoint(x, lower):
        return (
            "-infinity"
            if x is None and lower
            else ("+infinity" if x is None else f"{100*x:.3f}")
        )

    text = (
        " union ".join(
            "[" + endpoint(lo, True) + ", " + endpoint(hi, False) + "]" for lo, hi in intervals
        )
        if intervals
        else "empty"
    )
    return dict(
        intervals_probability_per_dollar=intervals,
        text_pp_per_dollar=text,
        bounded=bool(
            intervals and all(lo is not None and hi is not None for lo, hi in intervals)
        ),
        quadratic_coefficients=[a, b, d],
        confidence_level=0.95,
        note="Cluster/asymptotic AR-type score inversion; robust to weak relevance, conditional on valid IV and covariance assumptions.",
    )


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def markdown_table(table):
    def fmt(value):
        if value is None:
            return "undefined"
        if isinstance(value, (float, np.floating)):
            return "undefined" if not np.isfinite(value) else f"{value:.4g}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    return (
        "| "
        + " | ".join(map(str, table.columns))
        + " |\n| "
        + " | ".join(["---"] * len(table.columns))
        + " |\n"
        + "\n".join(
            "| " + " | ".join(fmt(v) for v in row) + " |"
            for row in table.itertuples(index=False, name=None)
        )
    )


def naive_ols(data):
    """Estimate the uncontrolled bill-tip association and its alternative uncertainty estimates."""
    import statsmodels.api as sm

    raw = sm.OLS(data.Y, sm.add_constant(data.D)).fit(cov_type="HC1")
    b = float(raw.params.D)
    u = raw.resid.to_numpy()
    x = data.D.to_numpy() - data.D.mean()
    den = x @ x
    inf = inference(b, x, u, den, data, len(data) - 2)
    return dict(
        coefficient=b,
        se_HC1=float(raw.bse.D),
        inference=inf,
        predicted_bias="Unobserved rider affluence/service quality may raise both bills and tips, biasing naive price comparisons upward; other selection can offset this.",
    )


def bundle(data, label, fe_names=("route", "date", "how")):
    """Fit the first stage, reduced form, IV and controlled OLS on one common sample.

    A contains residualized Z, D and Y. The IV variance uses y-beta*d,
    the structural residual, rather than an OLS residual on fitted D.
    Return estimates and diagnostics together so later checks reuse the same model.
    """
    data = data.dropna(subset=["Z", "D", "Y", *fe_names]).copy()
    groups = [pd.factorize(data[name], sort=True)[0] for name in fe_names]
    A, it = residualize(data[["Z", "D", "Y"]].to_numpy(), groups)
    z, d, y = A.T
    zz = z @ z
    zd = z @ d
    dd = d @ d
    n = len(data)
    rank = fe_rank(groups)
    df = n - rank - 1
    if zz < 1e-10 or dd < 1e-10:
        raise ValueError("No residual variation")
    pi = float(zd / zz)
    rho = float(z @ y / zz)
    beta = float(z @ y / zd) if abs(zd) > 1e-12 else np.nan
    ols = float(d @ y / dd)
    ud = d - pi * z
    uy = y - rho * z
    ui = y - beta * d
    uo = y - ols * d
    rows = []
    estimates = {}
    for model, b, x, u, den in [
        ("first_stage", pi, z, ud, zz),
        ("reduced_form", rho, z, uy, zz),
        ("iv", beta, z, ui, zd),
        ("ols_fe", ols, d, uo, dd),
    ]:
        infer = inference(b, x, u, den, data, df)
        infer.insert(0, "model", model)
        infer.insert(0, "specification", label)
        infer["coefficient"] = b
        rows.append(infer)
        estimates[model] = infer
    first_se = float(np.sqrt((ud @ ud) / df / zz))
    iv_se = float(np.sqrt((ui @ ui) / df * zz / (zd * zd)))
    summary = dict(
        specification=label,
        n=n,
        dates=int(data.date.nunique()),
        origin_tracts=int(data.pickup_census_tract.nunique()),
        routes=int(data.route.nunique()),
        fe_rank=rank,
        df_resid=df,
        residualization_iterations=it,
        first_stage=pi,
        first_stage_se_conventional=first_se,
        F_conventional=(pi / first_se) ** 2,
        partial_R2=float(1 - (ud @ ud) / (d @ d)),
        reduced_form=rho,
        iv=beta,
        iv_se_conventional=iv_se,
        ols_fe=ols,
    )
    arsets = {}
    for mode in ["date", "HAC7"]:
        V, refdf = score_cov(np.column_stack([z * uy, z * ud]), data, df, mode)
        V /= zz**2
        arsets[mode] = solve_ar(rho, pi, V, refdf)
    for model, infer in estimates.items():
        date = infer.loc[infer.covariance.eq("date")].iloc[0]
        for field in ["se", "ci_low", "ci_high", "p_value"]:
            summary[model + "_date_" + field] = float(date[field])
    summary["AR_date_set_pp_per_dollar"] = arsets["date"]["text_pp_per_dollar"]
    summary["AR_HAC7_set_pp_per_dollar"] = arsets["HAC7"]["text_pp_per_dollar"]
    np.testing.assert_allclose(beta, rho / pi, rtol=1e-10, atol=1e-10)
    return dict(
        summary=summary,
        inference=pd.concat(rows, ignore_index=True),
        ar_sets=arsets,
        data=data,
        A=A,
        groups=groups,
        rank=rank,
        df=df,
        pi=pi,
        rho=rho,
        beta=beta,
    )


def primary_and_sensitivities(valid):
    """Run the fixed primary/window/placebo menu without searching for favorable estimates."""
    daytime = valid.hour.ge(7) & valid.hour.lt(21)
    samples = []
    for days in [42, 28, 56]:
        samples.append(
            (f"daytime_{days}d", valid.loc[valid.day.ge(-days) & valid.day.lt(days) & daytime])
        )
    main = samples[0][1]
    samples.append(("exclude_transition_7days", main.loc[main.day.lt(-7) | main.day.ge(7)]))
    samples.append(
        (
            "night_placebo_42d",
            valid.loc[
                valid.day.ge(-42) & valid.day.lt(42) & (valid.hour.lt(5) | valid.hour.ge(23))
            ],
        )
    )
    fake = -28
    placebo = valid.loc[valid.day.ge(fake - 21) & valid.day.lt(fake + 21) & daytime].copy()
    placebo["Z"] = placebo.NewArea * placebo.day.ge(fake).astype(int)
    samples.append(("prepolicy_date_placebo_21d", placebo))
    return {label: bundle(sample, label) for label, sample in samples}


def primary_estimate_table(result):
    """Compact table with explicit units and the prespecified date uncertainty."""
    summary = result["summary"]
    rows = []
    for model, label, scale, unit in [
        ("first_stage", "First stage", 1, "dollars per Z exposure"),
        ("reduced_form", "Reduced form", 100, "percentage points per Z exposure"),
        ("iv", "IV / 2SLS", 100, "percentage points per dollar"),
    ]:
        rows.append(
            {
                "Model": label,
                "Unit": unit,
                "Estimate": scale * summary[model],
                "Date SE": scale * summary[model + "_date_se"],
                "95% CI low": scale * summary[model + "_date_ci_low"],
                "95% CI high": scale * summary[model + "_date_ci_high"],
                "p-value": summary[model + "_date_p_value"],
            }
        )
    return pd.DataFrame(rows)


def comparison_table(naive_result, primary_model):
    """Compare naive, controlled OLS and IV in common probability-point units."""
    summary = primary_model["summary"]
    naive_date = naive_result["inference"].query("covariance == 'date'").iloc[0]
    rows = [
        {
            "model": "Naive OLS",
            "estimate_pp_per_dollar": 100 * naive_result["coefficient"],
            "date_SE_pp": 100 * naive_date.se,
            "date_CI_low_pp": 100 * naive_date.ci_low,
            "date_CI_high_pp": 100 * naive_date.ci_high,
        }
    ]
    for key, label in [("ols_fe", "OLS + FE"), ("iv", "IV / 2SLS + FE")]:
        rows.append(
            {
                "model": label,
                "estimate_pp_per_dollar": 100 * summary[key],
                "date_SE_pp": 100 * summary[key + "_date_se"],
                "date_CI_low_pp": 100 * summary[key + "_date_ci_low"],
                "date_CI_high_pp": 100 * summary[key + "_date_ci_high"],
            }
        )
    return pd.DataFrame(rows)


def plot_comparison(table):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3.3))
    positions = np.arange(len(table))
    ax.errorbar(
        table.estimate_pp_per_dollar,
        positions,
        xerr=[
            table.estimate_pp_per_dollar - table.date_CI_low_pp,
            table.date_CI_high_pp - table.estimate_pp_per_dollar,
        ],
        fmt="o",
    )
    ax.set_yticks(positions, table.model)
    ax.axvline(0, color="gray", lw=0.8)
    ax.set(
        xlabel="Percentage points per $1; date-cluster 95% interval",
        title="Bill amount and positive recorded tipping: alternative estimates",
    )
    fig.tight_layout()
    return fig


def event_study(data, target):
    """Estimate weekly exposure interactions, omitting week -1, and test all pre-period leads."""
    sub = data.copy()
    sub["week"] = np.floor(sub.day / 7).astype(int)
    weeks = [int(w) for w in sorted(sub.week.unique()) if w != -1]
    X = np.column_stack([sub.NewArea.to_numpy() * sub.week.eq(w).to_numpy() for w in weeks])
    groups = codes(sub)
    A, _ = residualize(np.column_stack([sub[target].to_numpy(), X]), groups)
    y = A[:, 0]
    xr = A[:, 1:]
    b = np.linalg.lstsq(xr, y, rcond=None)[0]
    u = y - xr @ b
    df = len(sub) - fe_rank(groups) - np.linalg.matrix_rank(xr)
    meat, refdf = score_cov(xr * u[:, None], sub, df, "date")
    bread = np.linalg.inv(xr.T @ xr)
    V = bread @ meat @ bread
    c = critical(refdf)
    se = np.sqrt(np.diag(V))
    rows = pd.DataFrame(
        dict(
            target=target,
            week=weeks,
            coefficient=b,
            se_date=se,
            ci_low=b - c * se,
            ci_high=b + c * se,
        )
    )
    indices = [i for i, w in enumerate(weeks) if w < 0]
    v = V[np.ix_(indices, indices)]
    pre = b[indices]
    q = int(np.linalg.matrix_rank(v))
    F = float(pre @ np.linalg.pinv(v) @ pre / q)
    return rows, dict(
        target=target,
        pretrend_F=F,
        df_num=q,
        df_den=int(refdf),
        p_value=float(f.sf(F, q, refdf)),
        limitation="Nominal clustered joint pretrend diagnostic; nonrejection does not establish counterfactual parallel trends.",
    )


def plot_event_studies(tables, tests):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
    for ax, target, scale, label in [
        (axes[0], "Y", 100, "Percentage points"),
        (axes[1], "D", 1, "Dollars"),
    ]:
        table = tables[target]
        ax.errorbar(
            table.week,
            scale * table.coefficient,
            yerr=[
                scale * (table.coefficient - table.ci_low),
                scale * (table.ci_high - table.coefficient),
            ],
            fmt="o",
        )
        ax.axhline(0, color="gray")
        ax.axvline(-0.5, color="black", linestyle="--")
        ax.set(
            title=f"{target} event study; pretrend p={tests[target]['p_value']:.3f}",
            xlabel="Week relative to IV implementation",
            ylabel=label,
        )
    fig.tight_layout()
    return fig


def wild_test(result, first_stage=False, null_beta=0.0, draws=9999, seed=5200):
    """Run the null-imposed origin-cluster wild test using checked linear reabsorption."""
    data = result["data"]
    z, d, y = result["A"].T
    response = d if first_stage else y - null_beta * d
    ids = pd.factorize(data.pickup_census_tract)[0]
    g = ids.max() + 1
    n = len(data)
    zz = z @ z
    basis = np.zeros((n, g))
    basis[np.arange(n), ids] = response
    R, _ = residualize(basis, result["groups"])
    b_basis = z @ R / zz
    u_basis = R - z[:, None] * b_basis[None, :]
    H = np.zeros((g, g))
    np.add.at(H, ids, z[:, None] * u_basis)
    correction = g / (g - 1) * (n - 1) / result["df"]
    observed_b = float(b_basis.sum())
    observed_se = np.sqrt(correction * np.sum(H.sum(axis=1) ** 2)) / zz
    observed = observed_b / observed_se
    rng = np.random.default_rng(seed)
    weights = rng.choice([-1.0, 1.0], size=(g, draws))
    coefficients = b_basis @ weights
    se = np.sqrt(correction * np.sum((H @ weights) ** 2, axis=0)) / zz
    p = (1 + np.sum(np.abs(coefficients / se) >= abs(observed) - 1e-12)) / (draws + 1)
    direct, _ = residualize(response * weights[ids, 0], result["groups"])
    np.testing.assert_allclose(
        float(z @ direct[:, 0] / zz), coefficients[0], rtol=1e-8, atol=1e-8
    )
    return dict(
        test="First-stage pi=0" if first_stage else f"AR-type null beta={null_beta}",
        response="D" if first_stage else "Y-null_beta*D",
        origin_clusters=int(g),
        draws=draws,
        seed=seed,
        observed_t=float(observed),
        p_value=float(p),
        minimum_MC_p=1 / (draws + 1),
        limitation="Null-imposed origin wild cluster bootstrap-t, conditional on origin-cluster independence; not randomization of policy geography.",
    )


def leave_one_tract_out(main, lookup):
    """Omit each tract from both endpoints; keep every result as a spatial-leverage check."""
    rows = []
    for tract, group in sorted(lookup.items()):
        sub = main.loc[main.pickup_census_tract.ne(tract) & main.dropoff_census_tract.ne(tract)]
        r = bundle(sub, "omit_" + tract)["summary"]
        r["omitted_tract"] = tract
        r["tract_group"] = group
        rows.append(r)
    return pd.DataFrame(rows)


def diagnostic_rf(data, target, label):
    """Test a composition/selection outcome with the same instrument and fixed effects."""
    sub = data.dropna(subset=["Z", target, "route", "date", "how"]).copy()
    groups = codes(sub)
    A, _ = residualize(sub[["Z", target]].to_numpy(), groups)
    z, y = A.T
    zz = z @ z
    coef = float(z @ y / zz)
    df = len(sub) - fe_rank(groups) - 1
    inf = inference(coef, z, y - coef * z, zz, sub, df).query("covariance=='date'").iloc[0]
    return dict(
        diagnostic=label,
        n=len(sub),
        coefficient=coef,
        se_date=float(inf.se),
        ci_low=float(inf.ci_low),
        ci_high=float(inf.ci_high),
        p_value=float(inf.p_value),
    )


def robustness_audit(runs, event_tests, leaveout, boot_ar):
    s = runs["daytime_42d"]["summary"]
    n = runs["night_placebo_42d"]["summary"]
    p = runs["prepolicy_date_placebo_21d"]["summary"]
    window = "; ".join(
        f"{days}d: {100*runs[f'daytime_{days}d']['summary']['iv']:.2f} pp/$1, p={runs[f'daytime_{days}d']['summary']['iv_date_p_value']:.3f}"
        for days in [28, 42, 56]
    )
    transition = runs["exclude_transition_7days"]["summary"]
    rows = [
        [
            "Outcome pretrends",
            "Prior differential tipping movements could invalidate the comparison.",
            f"Y joint pretrend p={event_tests['Y']['p_value']:.3f}.",
            "Not rejected, but wide lead intervals cannot prove comparable counterfactual trends.",
        ],
        [
            "Fixed time windows",
            "A sign reversal, loss of relevance or materially changing precision could defeat a stable-effect claim.",
            window,
            "28-day inference is more favorable; 42-day primary and 56-day intervals include zero. Do not promote the favorable window.",
        ],
        [
            "Drop transition week",
            "If the price result comes only from transition-period composition, removal can attenuate or reverse it.",
            f"IV={100*transition['iv']:.2f} pp/$1; date CI [{100*transition['iv_date_ci_low']:.2f}, {100*transition['iv_date_ci_high']:.2f}].",
            "Point estimate attenuates; the interval remains inconclusive.",
        ],
        [
            "Untaxed-night placebo",
            "A relative shift where the fee does not apply warns that local pricing or interference matters.",
            f"D={n['first_stage']:.3f}, p={n['first_stage_date_p_value']:.3f}; Y RF={100*n['reduced_form']:.2f} pp, p={n['reduced_form_date_p_value']:.3f}.",
            "The price placebo actually raises a warning. The Y result is imprecise; do not subtract it or treat it as proof of daytime bias.",
        ],
        [
            "Fake pre-policy date",
            "A clear pre-policy Z-Y association would challenge causal timing.",
            f"Y RF={100*p['reduced_form']:.2f} pp, p={p['reduced_form_date_p_value']:.3f}; F={p['F_conventional']:.4f}; AR set all real.",
            "No precise placebo tipping effect; its weak-IV ratio is not a causal estimate.",
        ],
        [
            "Leave one tract out",
            "One influential tract could reverse or dominate the estimated price effect.",
            f"17 omissions; point range [{100*leaveout.iv.min():.2f}, {100*leaveout.iv.max():.2f}] pp/$1.",
            "Point signs stay positive, while reported uncertainty and identification concerns remain.",
        ],
        [
            "Dependence assumptions",
            "A significant result can disappear under credible shared-shock uncertainty.",
            f"Primary date p={s['iv_date_p_value']:.3f}; origin wild AR p={boot_ar['p_value']:.4f}.",
            "Inference changes. The primary date result and HAC intervals include zero; do not select the smallest p-value.",
        ],
        [
            "Weak-IV-robust inversion",
            "A Wald-based conclusion could be overturned by an unbounded or zero-containing AR set.",
            s["AR_date_set_pp_per_dollar"] + " pp/$1",
            "The primary AR set is bounded but contains zero, supporting the cautious conclusion.",
        ],
    ]
    return pd.DataFrame(
        rows, columns=["check", "what_could_overturn", "observed_result", "implication"]
    )


def exclusion_sensitivity(result, direct_effect_pp=(-2, -1, -0.5, 0, 0.5, 1, 2)):
    """Vary a non-price instrument-outcome association, measured in percentage points."""
    z, d, y = result["A"].T
    zd = z @ d
    rows = []
    for delta_pp in direct_effect_pp:
        delta = delta_pp / 100
        beta = (result["rho"] - delta) / result["pi"]
        u = y - delta * z - beta * d
        date = (
            inference(beta, z, u, zd, result["data"], result["df"])
            .query("covariance=='date'")
            .iloc[0]
        )
        rows.append(
            dict(
                direct_Z_effect_pp=delta_pp,
                adjusted_iv_pp_per_dollar=100 * beta,
                date_ci_low_pp=100 * date.ci_low,
                date_ci_high_pp=100 * date.ci_high,
            )
        )
    return pd.DataFrame(rows), dict(
        direct_effect_erasing_point_pp=100 * result["rho"],
        formula="beta(delta)=(reduced_form-delta)/first_stage",
        limitation="Illustrative direct-effect scenarios; no empirical bound on delta is asserted. Intervals condition on a fixed delta.",
    )


def plot_exclusion_sensitivity(table):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(table.direct_Z_effect_pp, table.adjusted_iv_pp_per_dollar, "o-")
    ax.fill_between(
        table.direct_Z_effect_pp, table.date_ci_low_pp, table.date_ci_high_pp, alpha=0.2
    )
    ax.axhline(0, color="gray")
    ax.axvline(0, color="gray", linestyle="--")
    ax.set(
        xlabel="Assumed direct instrument effect on tipping (pp)",
        ylabel="Adjusted price effect (pp/$1)",
        title="Exclusion sensitivity; date-cluster intervals conditional on each scenario",
    )
    fig.tight_layout()
    return fig


def rf_confounding_benchmarks(result):
    """Point-OVB geometry for the reduced-form numerator, not a full IV robustness value.

    Observed FE blocks are descriptive calibration points, not automatically valid
    upper bounds on a latent scalar's partial R2. All benchmark blocks are reported.
    """
    data = result["data"]
    z, d, y = result["A"].T
    zz = z @ z
    u = y - result["rho"] * z
    sse = u @ u
    scale = float(np.sqrt(sse / zz))
    fpoint = abs(result["rho"]) / scale
    rv = float(0.5 * (np.sqrt(fpoint**4 + 4 * fpoint**2) - fpoint**2))
    np.testing.assert_allclose(
        np.sqrt(rv * rv / (1 - rv)) * scale, abs(result["rho"]), rtol=1e-9, atol=1e-10
    )
    rows = []
    for omitted in ["route", "date", "how"]:
        retained = [name for name in ["route", "date", "how"] if name != omitted]
        groups = [pd.factorize(data[name], sort=True)[0] for name in retained]
        A, _ = residualize(data[["Z", "Y"]].to_numpy(), groups)
        zr, yr = A.T
        coef = float(zr @ yr / (zr @ zr))
        err = yr - coef * zr
        qz = float(1 - zz / (zr @ zr))
        qy = float(1 - sse / (err @ err))
        qz = max(0.0, qz)
        qy = max(0.0, qy)
        if qz * qy > 1e-15:
            a = qz * qy
            b = fpoint * fpoint * qz
            c = -fpoint * fpoint
            multiple = float((-b + np.sqrt(b * b - 4 * a * c)) / (2 * a))
            feasible = multiple * qz < 1 and multiple * qy <= 1
        else:
            multiple = np.nan
            feasible = False
        rows.append(
            dict(
                observed_control_block=omitted,
                partial_R2_Z_given_other_FE=qz,
                partial_R2_Y_given_Z_other_FE=qy,
                RF_without_block_pp=100 * coef,
                RF_shift_from_full_pp=100 * (coef - result["rho"]),
                equal_R2_multiple_to_erase_point=multiple if feasible else np.nan,
                admissible_equal_multiple=feasible,
            )
        )
    info = dict(
        target="Reduced-form coefficient on Z in Y~Z+FE; not the price coefficient in 2SLS",
        RV_point_common_partial_R2=rv,
        RF_point_pp=100 * result["rho"],
        partial_R2_formula="Bias magnitude = sqrt(qY*qZ/(1-qZ))*sqrt(SSE_RF/SS_Z_residual)",
        primary_already_includes_zero=bool(
            result["summary"]["iv_date_ci_low"] <= 0 <= result["summary"]["iv_date_ci_high"]
        ),
        statistical_significance_statement="No additional confounding is needed to lose 5% significance: the primary interval already includes zero.",
        limitation="RV refers only to erasing the reduced-form numerator under an omitted linear scalar. Unknown U may also change the first stage. FE blocks are joint observed associations, not formal latent-variable bounds; multiples are explicitly assumed calibration, not a sensemakr bound.",
    )
    return pd.DataFrame(rows), info


def intersect_intervals(intervals, lo=None, hi=None):
    out = []
    for a, b in intervals:
        left = max(-np.inf if a is None else a, -np.inf if lo is None else lo)
        right = min(np.inf if b is None else b, np.inf if hi is None else hi)
        if left <= right:
            out.append(
                [
                    None if np.isneginf(left) else float(left),
                    None if np.isposinf(right) else float(right),
                ]
            )
    return out


def merge_intervals(intervals):
    if not intervals:
        return []
    converted = sorted(
        [[-np.inf if a is None else a, np.inf if b is None else b] for a, b in intervals]
    )
    merged = [converted[0]]
    for a, b in converted[1:]:
        if a <= merged[-1][1] + 1e-12:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [
        [None if np.isneginf(a) else float(a), None if np.isposinf(b) else float(b)]
        for a, b in merged
    ]


def ar_with_violation_bound(result, delta_bound):
    """Union of date-AR sets over |delta|<=a, solved piecewise without a grid."""
    assert result["pi"] > 0
    z, d, y = result["A"].T
    zz = z @ z
    rho = result["rho"]
    pi = result["pi"]
    uy = y - rho * z
    ud = d - pi * z
    V, refdf = score_cov(
        np.column_stack([z * uy, z * ud]), result["data"], result["df"], "date"
    )
    V /= zz**2
    if np.linalg.eigvalsh(V).min() < -1e-12:
        raise ValueError("Non-PSD date covariance")
    left = (rho - delta_bound) / pi
    right = (rho + delta_bound) / pi
    sets = intersect_intervals(
        solve_ar(rho - delta_bound, pi, V, refdf)["intervals_probability_per_dollar"], hi=left
    )
    sets += [[float(left), float(right)]]
    sets += intersect_intervals(
        solve_ar(rho + delta_bound, pi, V, refdf)["intervals_probability_per_dollar"], lo=right
    )
    intervals = merge_intervals(sets)
    text = " union ".join(
        "["
        + ("-infinity" if a is None else f"{100*a:.3f}")
        + ", "
        + ("+infinity" if b is None else f"{100*b:.3f}")
        + "]"
        for a, b in intervals
    )
    return dict(intervals_probability_per_dollar=intervals, text_pp_per_dollar=text)


def observed_scale_iv_bounds(primary, runs, multiples=(0, 0.25, 0.5, 1, 2)):
    """Conditional IV bias bounds benchmarked against *observed outcome* placebo scales.

    Placebo estimates are not estimates or empirical upper bounds on delta. Their
    sampling uncertainty is displayed; envelope coverage conditions on assumed a.
    """
    benchmarks = []
    bounds = []
    for name in ["night_placebo_42d", "prepolicy_date_placebo_21d"]:
        r = runs[name]["summary"]
        B = abs(r["reduced_form"])
        benchmarks.append(
            dict(
                observed_benchmark=name,
                RF_Y_pp=100 * r["reduced_form"],
                SE_date_pp=100 * r["reduced_form_date_se"],
                CI_low_pp=100 * r["reduced_form_date_ci_low"],
                CI_high_pp=100 * r["reduced_form_date_ci_high"],
                p_value=r["reduced_form_date_p_value"],
                absolute_benchmark_pp=100 * B,
                multiple_erasing_primary_point=abs(primary["rho"]) / B if B > 0 else np.nan,
            )
        )
        for k in multiples:
            a = k * B
            ends = sorted(
                [(primary["rho"] - a) / primary["pi"], (primary["rho"] + a) / primary["pi"]]
            )
            envelope = ar_with_violation_bound(primary, a)
            bounds.append(
                dict(
                    observed_benchmark=name,
                    assumed_multiple=k,
                    assumed_abs_delta_bound_pp=100 * a,
                    conditional_point_lower_pp_per_dollar=100 * ends[0],
                    conditional_point_upper_pp_per_dollar=100 * ends[1],
                    date_AR_sensitivity_envelope_pp_per_dollar=envelope["text_pp_per_dollar"],
                )
            )
    return pd.DataFrame(benchmarks), pd.DataFrame(bounds)


def plot_conditional_bounds(table):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 3.5))
    for (label, group), color in zip(
        table.groupby("observed_benchmark", sort=False), ["#2E6DB4", "#b03a2e"]
    ):
        name = "Untaxed-night Y scale" if label == "night_placebo_42d" else "False-date Y scale"
        ax.fill_between(
            group.assumed_multiple,
            group.conditional_point_lower_pp_per_dollar,
            group.conditional_point_upper_pp_per_dollar,
            alpha=0.17,
            color=color,
        )
        ax.plot(
            group.assumed_multiple,
            group.conditional_point_lower_pp_per_dollar,
            "--",
            linewidth=1,
            color=color,
        )
        ax.plot(
            group.assumed_multiple,
            group.conditional_point_upper_pp_per_dollar,
            label=name,
            linewidth=1,
            color=color,
        )
    ax.axhline(0, color="gray")
    ax.set(
        xlabel="Assumed bound multiple κ of observed placebo outcome scale",
        ylabel="Price coefficient (pp/$1)",
        title="Conditional point-bias bounds, not confidence intervals",
    )
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def validate_iv_reference(main):
    """Independent standard-library dense full-FE IV and score checks on real trips."""
    from scipy.linalg import qr
    from statsmodels.sandbox.regression.gmm import IV2SLS

    sub = main.loc[main.day.ge(-5) & main.day.lt(5)].copy()
    r = bundle(sub, "validation")
    W = pd.get_dummies(sub[["route", "date", "how"]].astype(str), dtype=float).to_numpy()
    Q, R, pivot = qr(W, mode="economic", pivoting=True)
    rank = int(np.sum(np.abs(np.diag(R)) > 1e-9))
    W = Q[:, :rank]
    X = np.column_stack([W, sub.D])
    Z = np.column_stack([W, sub.Z])
    fitted = IV2SLS(sub.Y.to_numpy(), X, Z).fit()
    b = float(fitted.params[-1])
    np.testing.assert_allclose(b, r["beta"], rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(
        fitted.bse[-1], r["summary"]["iv_se_conventional"], rtol=1e-7, atol=1e-7
    )
    Xhat = Z @ np.linalg.lstsq(Z, X, rcond=None)[0]
    influence = (np.linalg.inv(Xhat.T @ X)[-1] @ Xhat.T) * fitted.resid
    totals = pd.Series(influence, index=sub.date).groupby(level=0).sum()
    g = len(totals)
    se = np.sqrt(g / (g - 1) * (len(sub) - 1) / (len(sub) - rank - 1) * np.sum(totals**2))
    np.testing.assert_allclose(se, r["summary"]["iv_date_se"], rtol=1e-7, atol=1e-7)
    # Independently check AR inversion against candidate-outcome regressions.
    z, d, y = r["A"].T
    for beta0 in [-0.1, -0.01, 0, 0.01, 0.1]:
        outcome = y - beta0 * d
        coef = float(z @ outcome / (z @ z))
        u = outcome - coef * z
        variance, refdf = score_cov(z * u, sub, r["df"], "date")
        variance = float(variance[0, 0] / (z @ z) ** 2)
        accepted = coef * coef <= critical(refdf) ** 2 * variance + 1e-12
        intervals = r["ar_sets"]["date"]["intervals_probability_per_dollar"]
        included = any(
            (lo is None or beta0 >= lo - 1e-12) and (hi is None or beta0 <= hi + 1e-12)
            for lo, hi in intervals
        )
        assert accepted == included
    return dict(
        status="PASS",
        real_trip_subset_n=len(sub),
        full_FE_rank=rank,
        checks=[
            "Dense statsmodels IV2SLS coefficient",
            "Dense full-FE conventional IV SE",
            "Structural-error date-cluster sandwich SE",
            "Analytic AR confidence-set inversion at five candidate nulls",
        ],
    )


def validate_violation_bounds(primary):
    z, d, y = primary["A"].T
    zz = z @ z
    rho = primary["rho"]
    pi = primary["pi"]
    uy = y - rho * z
    ud = d - pi * z
    V, refdf = score_cov(
        np.column_stack([z * uy, z * ud]), primary["data"], primary["df"], "date"
    )
    V /= zz**2
    for a in [0, 0.005, 0.02]:
        envelope = ar_with_violation_bound(primary, a)
        if a == 0:
            np.testing.assert_allclose(
                envelope["intervals_probability_per_dollar"],
                primary["ar_sets"]["date"]["intervals_probability_per_dollar"],
                rtol=1e-9,
                atol=1e-9,
            )
        for beta in [-0.1, -0.02, 0, 0.03, 0.1, 0.2]:
            variance = V[0, 0] - 2 * beta * V[0, 1] + beta * beta * V[1, 1]
            accepted = (
                max(abs(rho - pi * beta) - a, 0) ** 2 <= critical(refdf) ** 2 * variance + 1e-12
            )
            included = any(
                (lo is None or beta >= lo - 1e-12) and (hi is None or beta <= hi + 1e-12)
                for lo, hi in envelope["intervals_probability_per_dollar"]
            )
            assert accepted == included
    return "PASS: piecewise sensitivity envelopes match direct minimized AR inequalities; zero violation reproduces primary AR set."


def build_results(
    snapshot,
    main_trips,
    primary_model,
    event_tests,
    first_stage_bootstrap,
    ar_bootstrap,
    exclusion_info,
    strength_info,
    control_benchmarks,
    placebo_benchmarks,
    sensitivity_bounds,
    robustness_results,
    validation,
):
    """Collect estimates and assumptions in one numerical summary."""
    summary = primary_model["summary"]
    return clean_json(
        {
            "question": snapshot["research_question"],
            "design": "Conditional IV / 2SLS, one policy-eligibility instrument",
            "treatment": "Recorded pre-tip bill, fare+additional_charges",
            "outcome": "Positive recorded tip indicator",
            "instrument": "NewArea*Post",
            "estimate": summary["iv"],
            "se": summary["iv_date_se"],
            "n": summary["n"],
            "unit": "probability per $1; multiply by 100 for percentage points",
            "date_cluster_95_interval": [summary["iv_date_ci_low"], summary["iv_date_ci_high"]],
            "date_cluster_p_value": summary["iv_date_p_value"],
            "baseline_probability": float(main_trips.Y.mean()),
            "first_stage": summary["first_stage"],
            "first_stage_F_conventional": summary["F_conventional"],
            "reduced_form": summary["reduced_form"],
            "AR_confidence_sets": primary_model["ar_sets"],
            "event_tests": event_tests,
            "wild_first_stage": first_stage_bootstrap,
            "wild_AR_beta_zero": ar_bootstrap,
            "sensitivity": exclusion_info,
            "inference_disagreement": "Origin wild AR-type beta=0 rejects under origin independence; primary date-cluster and HAC IV intervals include zero. Primary inference is not selected from these results.",
            "reduced_form_confounding_strength": strength_info,
            "observed_control_benchmarks": control_benchmarks.to_dict(orient="records"),
            "observed_placebo_outcome_benchmarks": placebo_benchmarks.to_dict(orient="records"),
            "conditional_IV_sensitivity_bounds": sensitivity_bounds.to_dict(orient="records"),
            "robustness_audit": robustness_results.to_dict(orient="records"),
            "validation": validation,
            "decision_threshold_pp": 1.0,
            "identified_bill_response_pp": 100 * summary["reduced_form"],
            "causal_status": "Suggestive conditional estimate; exclusion, comparison and dependence assumptions remain unresolved",
            "scope": "Completed local nonshared trips, 9 new and 8 control tracts, one date; not Uber-only or true any-tip incidence",
            "nonlinearity": "Local IV summary; unrestricted nonlinear price-response curve is not identified by one binary instrument.",
        }
    )


def run_analysis(data_file=None):
    """Reproduce the primary model, every retained check, and the numerical summary."""
    data_file = PROJECT_ROOT / "trips_clean.csv" if data_file is None else Path(data_file)
    trips, valid_trips, main_trips = load_data(data_file)
    metadata = STUDY_METADATA
    snapshot = metadata
    sharing_reports = trips
    attrition = pd.DataFrame(snapshot["audit"]["attrition"])
    group_period = (
        main_trips.groupby(["NewArea", "post"])
        .agg(trips=("trip_id", "size"), mean_bill=("D", "mean"), tip_probability=("Y", "mean"))
        .reset_index()
    )
    group_period["positive_tip_pct"] = 100 * group_period.tip_probability
    wide = group_period.pivot(
        index="NewArea", columns="post", values=["mean_bill", "tip_probability"]
    )
    bill_change = wide["mean_bill"][1] - wide["mean_bill"][0]
    tip_change = wide["tip_probability"][1] - wide["tip_probability"][0]
    raw_bill_did = float(bill_change.loc[1] - bill_change.loc[0])
    raw_tip_did = float(tip_change.loc[1] - tip_change.loc[0])
    weekly_groups = (
        main_trips.assign(week=main_trips.day // 7)
        .groupby(["NewArea", "week"])
        .agg(trips=("trip_id", "size"), mean_bill=("D", "mean"), tip_probability=("Y", "mean"))
        .reset_index()
    )
    weekly_groups["positive_tip_pct"] = 100 * weekly_groups.tip_probability
    naive_result = naive_ols(main_trips)
    naive_inference = naive_result["inference"]
    specification_runs = primary_and_sensitivities(valid_trips)
    primary_model = specification_runs["daytime_42d"]
    primary_summary = primary_model["summary"]
    specification_results = pd.DataFrame(
        [run["summary"] for run in specification_runs.values()]
    )
    covariance_results = pd.concat([run["inference"] for run in specification_runs.values()])
    fe_plan = [
        ("Area + post", ("NewArea", "post")),
        ("Route + post", ("route", "post")),
        ("Route + date", ("route", "date")),
        ("Route + date + hour/week", ("route", "date", "how")),
    ]
    nested_runs = {label: bundle(main_trips, label, fe_names=names) for label, names in fe_plan}
    nested_rows = []
    for label, run in nested_runs.items():
        s = run["summary"]
        nested_rows.append(
            {
                "Controls": label,
                "N": s["n"],
                "FS ($)": s["first_stage"],
                "FS date SE": s["first_stage_date_se"],
                "FS CI low": s["first_stage_date_ci_low"],
                "FS CI high": s["first_stage_date_ci_high"],
                "Conventional F": s["F_conventional"],
                "Partial R2": s["partial_R2"],
                "RF (pp)": 100 * s["reduced_form"],
                "RF date SE": 100 * s["reduced_form_date_se"],
                "RF CI low": 100 * s["reduced_form_date_ci_low"],
                "RF CI high": 100 * s["reduced_form_date_ci_high"],
                "IV (pp/$1)": 100 * s["iv"],
                "IV date SE": 100 * s["iv_date_se"],
                "IV CI low": 100 * s["iv_date_ci_low"],
                "IV CI high": 100 * s["iv_date_ci_high"],
                "IV p-value": s["iv_date_p_value"],
                "Date AR set (pp/$1)": s["AR_date_set_pp_per_dollar"],
            }
        )
    nested_fe_table = pd.DataFrame(nested_rows)
    np.testing.assert_allclose(
        nested_runs["Area + post"]["beta"], raw_tip_did / raw_bill_did, atol=1e-10
    )
    for field in ["first_stage", "reduced_form", "iv", "iv_date_se"]:
        np.testing.assert_allclose(
            nested_runs["Route + date + hour/week"]["summary"][field],
            primary_summary[field],
            atol=1e-10,
        )
    origin_counts = main_trips.groupby("pickup_census_tract").size()
    route_periods = main_trips.groupby("route").post.nunique()
    common_routes = route_periods.index[route_periods.eq(2)]
    common_trips = main_trips.loc[main_trips.route.isin(common_routes)].copy()
    support_summary = pd.DataFrame(
        [
            {"Quantity": "All primary trips", "Count": len(main_trips)},
            {"Quantity": "NewArea=1 trips, all dates", "Count": int(main_trips.NewArea.sum())},
            {
                "Quantity": "NewArea=0 control trips, all dates",
                "Count": int(main_trips.NewArea.eq(0).sum()),
            },
            {"Quantity": "Z=1 trips", "Count": int(main_trips.Z.sum())},
            {"Quantity": "Z=0 trips", "Count": int(main_trips.Z.eq(0).sum())},
            {"Quantity": "Origin clusters", "Count": len(origin_counts)},
            {"Quantity": "Smallest origin cluster", "Count": int(origin_counts.min())},
            {"Quantity": "Largest origin cluster", "Count": int(origin_counts.max())},
            {"Quantity": "Routes in both periods", "Count": len(common_routes)},
            {"Quantity": "Trips on routes in both periods", "Count": len(common_trips)},
            {
                "Quantity": "Trips on one-period routes",
                "Count": len(main_trips) - len(common_trips),
            },
        ]
    )
    common_route_model = bundle(common_trips, "common_routes_only")
    support_rows = []
    for label, run in [
        ("Primary", primary_model),
        ("Both-period routes only", common_route_model),
    ]:
        s = run["summary"]
        support_rows.append(
            {
                "Sample": label,
                "N": s["n"],
                "Routes": s["routes"],
                "FS ($)": s["first_stage"],
                "FS date SE": s["first_stage_date_se"],
                "FS CI low": s["first_stage_date_ci_low"],
                "FS CI high": s["first_stage_date_ci_high"],
                "Conventional F": s["F_conventional"],
                "Partial R2": s["partial_R2"],
                "RF (pp)": 100 * s["reduced_form"],
                "RF date SE": 100 * s["reduced_form_date_se"],
                "RF CI low": 100 * s["reduced_form_date_ci_low"],
                "RF CI high": 100 * s["reduced_form_date_ci_high"],
                "IV (pp/$1)": 100 * s["iv"],
                "IV date SE": 100 * s["iv_date_se"],
                "95% CI low": 100 * s["iv_date_ci_low"],
                "95% CI high": 100 * s["iv_date_ci_high"],
                "Date AR set (pp/$1)": s["AR_date_set_pp_per_dollar"],
            }
        )
    common_route_table = pd.DataFrame(support_rows)
    comparison = comparison_table(naive_result, primary_model)
    event_tables = {}
    event_tests = {}
    for outcome in ["Y", "D"]:
        event_tables[outcome], event_tests[outcome] = event_study(main_trips, outcome)
    window_table = specification_results.copy()
    probability_columns = [
        "reduced_form",
        "iv",
        "iv_date_se",
        "iv_date_ci_low",
        "iv_date_ci_high",
    ]
    window_table[probability_columns] *= 100
    ar_table = pd.DataFrame(
        [
            {"Covariance": name, "AR set (pp/$1)": result["text_pp_per_dollar"]}
            for name, result in primary_model["ar_sets"].items()
        ]
    )
    first_stage_bootstrap = wild_test(primary_model, first_stage=True)
    ar_bootstrap = wild_test(primary_model, null_beta=0.0)
    leaveout_results = leave_one_tract_out(main_trips, snapshot["tract_lookup"])
    all_daytime_reports = sharing_reports.loc[
        sharing_reports.day.between(-42, 41) & sharing_reports.hour.between(7, 20)
    ]
    diagnostics = [
        diagnostic_rf(main_trips, "trip_miles", "distance_miles"),
        diagnostic_rf(main_trips, "duration_min", "duration_minutes"),
        diagnostic_rf(all_daytime_reports, "shared_request", "shared_request_fraction"),
    ]
    diagnostic_table = pd.DataFrame(diagnostics)
    robustness_results = robustness_audit(
        specification_runs, event_tests, leaveout_results, ar_bootstrap
    )
    review_audit = pd.DataFrame(
        [
            {
                "check": "Incremental fixed effects",
                "what_could_overturn": "Large changes after route adjustment challenge a stable-effect reading.",
                "observed_result": f"Area/post IV={nested_fe_table.iloc[0]['IV (pp/$1)']:.2f}; full IV={100 * primary_model['beta']:.2f} pp/$1; all date intervals include zero.",
                "implication": "Route adjustment changes composition and weighting; retain all steps and justify controls.",
            },
            {
                "check": "Both-period route support",
                "what_could_overturn": "One-period routes could drive the result in an unbalanced trip sample.",
                "observed_result": f"Removed {len(main_trips) - len(common_trips)} trips; restricted IV={100 * common_route_model['beta']:.3f} pp/$1.",
                "implication": "This narrow support restriction barely changes the estimate; it does not correct endogenous selection.",
            },
            {
                "check": "Raw control-area bill decline",
                "what_could_overturn": "A control-specific price shock would undermine the counterfactual comparison.",
                "observed_result": f"NewArea bill change={bill_change.loc[1]:+.3f}; control={bill_change.loc[0]:+.3f} dollars.",
                "implication": "Relative relevance is present, but the control decline needs substantive explanation.",
            },
        ]
    )
    robustness_results = pd.concat([robustness_results, review_audit], ignore_index=True)
    exclusion_scenarios, exclusion_info = exclusion_sensitivity(primary_model)
    control_benchmarks, strength_info = rf_confounding_benchmarks(primary_model)
    placebo_benchmarks, sensitivity_bounds = observed_scale_iv_bounds(
        primary_model, specification_runs
    )
    validation = validate_iv_reference(main_trips)
    np.testing.assert_allclose(primary_summary["first_stage"], 1.1517879482763205, atol=1e-08)
    np.testing.assert_allclose(
        primary_summary["F_conventional"], 31.879425452520742, atol=1e-07
    )
    results = build_results(
        snapshot=snapshot,
        main_trips=main_trips,
        primary_model=primary_model,
        event_tests=event_tests,
        first_stage_bootstrap=first_stage_bootstrap,
        ar_bootstrap=ar_bootstrap,
        exclusion_info=exclusion_info,
        strength_info=strength_info,
        control_benchmarks=control_benchmarks,
        placebo_benchmarks=placebo_benchmarks,
        sensitivity_bounds=sensitivity_bounds,
        robustness_results=robustness_results,
        validation=validation,
    )
    results["review_diagnostics"] = clean_json(
        {
            "group_period_means": group_period.to_dict(orient="records"),
            "weekly_group_means": weekly_groups.to_dict(orient="records"),
            "nested_fixed_effects": nested_fe_table.to_dict(orient="records"),
            "sample_support": support_summary.to_dict(orient="records"),
            "common_route_comparison": common_route_table.to_dict(orient="records"),
            "new_diagnostics_status": "Added after primary estimation for transparency, not selected by significance",
        }
    )
    return results


def export_results(results, destination):
    """Write and read back the numerical contract consumed by the dashboard."""
    exported = clean_json(dict(results))
    exported.update(
        {
            "schema_version": 1,
            "estimand": "Conditional local IV bill response on completed nonshared rides",
            "baseline": results["baseline_probability"],
            "input_sha256": INPUT_SHA256,
            "primary_inference": {
                "covariance": "date-cluster CR1",
                "confidence_level": 0.95,
                "reference_df": 83,
                "interval": "Wald t; conditional on IV and dependence assumptions",
            },
        }
    )
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(exported, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    loaded = json.loads(destination.read_text(encoding="utf-8"))
    assert loaded == exported
    return loaded


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce the Chicago IV results.json from the cleaned CSV."
    )
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "trips_clean.csv")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results.json")
    args = parser.parse_args()
    results = export_results(run_analysis(args.data), args.output)
    print(f"Wrote {args.output.resolve()}")
    print(
        f"N={results['n']:,}; IV={100*results['estimate']:.6f} pp/$1; date SE={100*results['se']:.6f} pp/$1"
    )
    print(
        "Date-cluster 95% interval:",
        [100 * x for x in results["date_cluster_95_interval"]],
        "pp/$1",
    )


if __name__ == "__main__":
    main()
