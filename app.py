"""Explore bill-change scenarios using the notebook's exported IV results."""

import json
import math
from numbers import Integral
from pathlib import Path

RESULTS_PATH = Path(__file__).with_name("results.json")


def load_results(path=RESULTS_PATH):
    """Read the analysis export and validate the quantities used by the app."""
    with Path(path).open(encoding="utf-8") as source:
        results = json.load(source)
    required = ["question", "estimate", "se", "n", "date_cluster_95_interval", "first_stage"]
    missing = [name for name in required if name not in results]
    if missing:
        raise ValueError("Missing results fields: " + ", ".join(missing))
    for name in ["estimate", "se", "first_stage"]:
        if isinstance(results[name], bool) or not math.isfinite(float(results[name])):
            raise ValueError(f"The exported {name} must be a finite number.")
    if results["se"] < 0:
        raise ValueError("The exported standard error cannot be negative.")
    interval = results["date_cluster_95_interval"]
    if len(interval) != 2 or not all(math.isfinite(float(value)) for value in interval):
        raise ValueError("The date-cluster interval must have two finite endpoints.")
    if not interval[0] <= results["estimate"] <= interval[1]:
        raise ValueError("The exported estimate must lie within its reported interval.")
    if isinstance(results["n"], bool) or not isinstance(results["n"], Integral) or results["n"] <= 0:
        raise ValueError("The exported sample size must be a positive integer.")
    return results


def calculate_scenario(results, bill_change, affected_rides):
    """Scale the exported coefficient and interval for a fixed scenario.

    Estimates are stored as probability changes per dollar. Counts are expected
    changes in recorded-tip rides, not observed orders or total tip dollars.
    """
    if isinstance(bill_change, bool) or not math.isfinite(float(bill_change)) or bill_change < 0:
        raise ValueError("The bill increase must be finite and nonnegative.")
    if isinstance(affected_rides, bool) or not isinstance(affected_rides, Integral) or affected_rides < 0:
        raise ValueError("Affected rides must be a nonnegative integer.")
    change = float(bill_change)
    rides = int(affected_rides)
    estimate = float(results["estimate"]) * change
    low, high = (float(endpoint) * change for endpoint in results["date_cluster_95_interval"])
    return {
        "bill_change": change,
        "affected_rides": rides,
        "probability_change": estimate,
        "probability_change_ci": [low, high],
        "probability_change_pp": 100 * estimate,
        "probability_change_ci_pp": [100 * low, 100 * high],
        "additional_tip_rides": rides * estimate,
        "additional_tip_rides_ci": [rides * low, rides * high],
        "above_reference_shift": change > abs(float(results["first_stage"])),
    }


def interval_text(interval, scale=1.0, digits=2):
    """Format a finite or unbounded interval without clipping negative values."""
    low, high = interval
    left = "−∞" if low is None else f"{scale * low:+,.{digits}f}"
    right = "+∞" if high is None else f"{scale * high:+,.{digits}f}"
    return f"[{left}, {right}]"


def main():
    import streamlit as st

    st.set_page_config(page_title="Bill amount and recorded tipping", layout="wide")
    st.title("How would a bill change affect recorded tipping?")
    try:
        results = load_results()
    except FileNotFoundError:
        st.error("results.json is missing. Generate the analysis export before opening the app.")
        st.code("python -m src.analysis", language="bash")
        st.stop()
    except (ValueError, TypeError, KeyError) as error:
        st.error(f"The analysis export could not be read: {error}")
        st.stop()

    st.caption(f"{results['question']}  |  IV / 2SLS, N = {results['n']:,}")
    primary_interval = results["date_cluster_95_interval"]
    if primary_interval[0] <= 0 <= primary_interval[1]:
        st.warning(
            "INCONCLUSIVE: the primary 95% interval includes zero. The positive point estimate "
            "does not establish that higher bills increase tipping."
        )
    st.write(
        "Explore a hypothetical increase in the bill before tips. The calculation assumes the "
        "estimated local price response applies to the affected rides. It remains conditional on "
        "the instrument and comparison-group assumptions."
    )

    st.sidebar.header("Your scenario")
    bill_change = st.sidebar.number_input(
        "Increase in the pre-tip bill ($)",
        min_value=0.0,
        max_value=5.0,
        value=1.0,
        step=0.25,
        format="%.2f",
        key="bill_change",
    )
    affected_rides = st.sidebar.number_input(
        "Number of affected rides",
        min_value=0,
        max_value=1_000_000,
        value=1000,
        step=100,
        key="affected_rides",
    )
    scenario = calculate_scenario(results, bill_change, affected_rides)

    first, second, third = st.columns(3)
    first.metric("Change in tip probability", f"{scenario['probability_change_pp']:+.2f} pp")
    first.caption("Date-cluster 95% interval: " + interval_text(scenario["probability_change_ci_pp"]) + " pp")
    second.metric("Additional rides with a recorded tip", f"{scenario['additional_tip_rides']:+,.1f}")
    second.caption("Date-cluster 95% interval: " + interval_text(scenario["additional_tip_rides_ci"], digits=1))
    third.metric("Rides in the scenario", f"{affected_rides:,}")
    third.caption(f"Bill increase: ${bill_change:.2f} per ride")

    st.write(
        f"For **{affected_rides:,} affected rides** and a **${bill_change:.2f} bill increase**, "
        f"the estimated change is **{scenario['additional_tip_rides']:+,.1f} rides with a positive "
        f"recorded tip**, with a 95% interval of "
        f"**{interval_text(scenario['additional_tip_rides_ci'], digits=1)}**."
    )
    st.caption(
        "Counts are expected changes, so they can be fractional. Negative interval endpoints "
        "retain the possibility of fewer recorded-tip rides. The interval scales coefficient "
        "uncertainty for a fixed scenario; it does not include uncertainty about affected demand "
        "or whether the identifying assumptions hold."
    )

    reference_shift = abs(float(results["first_stage"]))
    st.info(
        f"The instrument's average bill shift is ${reference_shift:.3f}. Every scenario here scales "
        "a local IV coefficient linearly; one binary instrument does not identify a full nonlinear "
        "price-response curve. Even smaller changes require this scaling assumption."
    )
    if scenario["above_reference_shift"]:
        st.warning(
            f"This ${bill_change:.2f} change exceeds the ${reference_shift:.3f} reference shift. "
            "It involves additional extrapolation beyond the study's average price movement."
        )

    ar_sets = results.get("AR_confidence_sets", {}).get("date", {})
    ar_intervals = ar_sets.get("intervals_probability_per_dollar", [])
    if ar_intervals:
        if bill_change == 0:
            ar_text = "[+0.00, +0.00]"
        else:
            ar_text = " union ".join(interval_text(part, scale=100 * bill_change) for part in ar_intervals)
        st.caption(
            "Weak-IV-robust date AR-type set for the probability change: " + ar_text + " pp. "
            "This also depends on valid instruments and the assumed error dependence."
        )

    with st.expander("Study estimates and scope"):
        st.write(f"Primary estimate: **{100 * results['estimate']:+.3f} pp per $1**.")
        st.write(f"Date-cluster standard error: **{100 * results['se']:.3f} pp per $1**.")
        st.write("Date-cluster 95% interval: **" + interval_text(primary_interval, scale=100, digits=3) + " pp per $1**.")
        if "date_cluster_p_value" in results:
            st.write(f"Primary p-value: **{results['date_cluster_p_value']:.3f}**.")
        if "first_stage_F_conventional" in results:
            st.write(f"Conventional first-stage F: **{results['first_stage_F_conventional']:.2f}**.")
        st.write(results.get("scope", "Completed local nonshared Chicago rides."))
        st.write(
            "The outcome is a positive recorded tip. Tips are rounded and cash tips are absent. "
            "Fee salience, rider selection, local price shocks and shared shocks remain concerns. "
            "The analysis does not establish a permanent pricing recommendation or effects on driver earnings."
        )
    st.download_button(
        "Download analysis results",
        data=json.dumps(results, indent=2, allow_nan=False),
        file_name="results.json",
        mime="application/json",
    )


if __name__ == "__main__":
    main()
