"""Collect the manuscript's numerical results and check the printed values."""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageChops
from scipy.stats import norm


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
INTERMEDIATE = ROOT / "engine/archive_inputs/results"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def manuscript_numbers():
    fitted = read_json(RESULTS / "one_sided_summary.json")
    primitive = read_json(INTERMEDIATE / "summary.json")
    geometric = read_json(INTERMEDIATE / "selected_summary.json")
    stats = pd.read_csv(INTERMEDIATE / "predictor_discovery_statistics.csv")
    baseline = fitted["models"][0]
    return {
        "section_4_4": read_json(RESULTS / "investor_verification.json")["section_4_4"],
        "section_4_4_largest_Table_2_difference": float(pd.read_csv(RESULTS / "Table_2.csv").Diff.max()),
        "section_5": read_json(RESULTS / "section_5_illustration.json"),
        "section_6_1": {
            "panel_start": primitive["sample"]["date_start"],
            "panel_end": primitive["sample"]["date_end"],
            "predictors": len(stats),
            "discovery_months": stats["T"].agg(["min", "mean", "median", "max"]).to_dict(),
            "Sharpe_ratio": stats.x.agg(["mean", "median", "std", "skew", "kurt", "min", "max"]).to_dict(),
            "negative_observations": int((stats.x < 0).sum()),
            "observations_above_cutoff": int((stats.x >= fitted["zcrit"] * stats.se).sum()),
        },
        "section_6_6": {
            "one_sided_cutoff": fitted["zcrit"],
            "baseline": {key: baseline[key] for key in (
                "atom_weight", "null_prevalence", "delta1", "tau1", "p", "mean_K", "loglik",
                "family_FDR", "selected_FDR", "point_selected_FDR",
            )},
            "flexible_single_loglik": primitive["flexible_single"]["loglik"],
            "best_fixed_count_loglik": primitive["baseline"]["loglik"],
            "best_fixed_count": primitive["baseline"]["K"],
            "parametric_bootstrap": fitted["bootstrap"],
            "calendar_stability": fitted["calendar"],
            "null_bootstrap_SD": primitive["null_calibration"]["pooled_z_sd"],
            "null_bootstrap_positive_tail": fitted["null_bootstrap_tail_at_1point645"],
            "candidate_archive_simulation": fitted["verification"]["archive_simulation"],
        },
        "section_6_7": {
            "training_predictors": int(((stats.Year <= 2009) & (stats.SampleEndYear <= 2009)).sum()),
            "holdout_predictors": geometric["validation"]["N"],
            "observed_mean": geometric["validation"]["mean_observed"],
            "free_scale_training": {key: primitive["validation_free_train"][key] for key in (
                "K", "null_scale", "loglik", "delta1", "tau1",
            )},
            "MSE_interval_vs_single": geometric["validation"]["MSE_minus_single_interval"],
            "MSE_interval_vs_flexible": geometric["validation"]["MSE_minus_flexible_interval"],
            "portfolio": fitted["portfolio_validation"],
        },
        "section_7_6": fitted["sfdr"],
        "appendix_A_4": {
            "studentization_error": geometric["verification"]["unit_transformation_error"],
            "quadrature_selected_error": fitted["verification"]["quadrature_selected_error"],
        },
    }


def check_printed(actual, expected, location):
    try:
        target = float(expected.rstrip("%"))
    except ValueError:
        if str(actual) != expected:
            raise AssertionError(f"{location}: expected {expected!r}, got {actual!r}")
        return
    value = float(str(actual).rstrip("%"))
    if expected.endswith("%") != str(actual).endswith("%"):
        value *= 100 if expected.endswith("%") else 0.01
    precision = len(expected.rstrip("%").partition(".")[2])
    tolerance = 0.5 * 10 ** (-precision) + 1e-12 if precision else 1e-12
    if not np.isfinite(value) or abs(value - target) > tolerance:
        raise AssertionError(f"{location}: expected {expected}, got {actual}")


def check_tables(reference):
    counts = {}
    for table, expected_rows in reference.items():
        with (RESULTS / f"{table}.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.reader(file))
        expected_data = expected_rows[1:]
        assert len(rows) - 1 == len(expected_data), table
        for index, (actual, expected) in enumerate(zip(rows[1:], expected_data, strict=True), start=1):
            for column, (value, target) in enumerate(zip(actual, expected, strict=True), start=1):
                check_printed(value, target, f"{table}, row {index}, column {column}")
        counts[table] = len(expected_data)
    # Table 1 is the literature comparison transcribed from the original exhibit.
    assert (RESULTS / "Table_1.csv").read_bytes() == (
        ROOT / "engine/static_inputs/Table_1.csv"
    ).read_bytes()
    counts["Table_1"] = len(pd.read_csv(RESULTS / "Table_1.csv"))
    return counts


def check_prose(numbers, expected):
    for item in expected:
        keys = item["result"].split(".")
        actual = numbers
        for key in keys:
            actual = actual[int(key)] if isinstance(actual, list) else actual[key]
        check_printed(actual, item["displayed"], item["result"])
    appendix = numbers["appendix_A_4"]
    assert appendix["studentization_error"] < 1e-9
    assert appendix["quadrature_selected_error"] < 1e-10
    return len(expected)


def check_figures():
    matching = []
    for i in range(1, 9):
        name = f"Figure_{i}.png"
        with Image.open(ROOT / "manuscript_exhibits" / name) as source:
            original = source.convert("RGB")
        with Image.open(ROOT / "figures" / name) as generated:
            rebuilt = generated.convert("RGB")
        if rebuilt.width < 100 or rebuilt.height < 100:
            raise ValueError(f"Invalid rendered size for {name}")
        if original.size == rebuilt.size and ImageChops.difference(original, rebuilt).getbbox() is None:
            matching.append(name)
    return matching


def check_uncertain_budget():
    # Section 7.6.2 requires one cutoff that works for every retained count.
    counts = np.arange(1, 21)
    rows = {"K": counts}
    for cutoff in (3.2, 3.2635):
        size = -np.expm1(counts * norm.logcdf(cutoff))
        power = -np.expm1(counts * norm.logcdf(cutoff - 2))
        rows[f"FDR_at_{cutoff}"] = .9 * size / (.9 * size + .1 * power)
    assert max(rows["FDR_at_3.2"]) > .10
    assert max(rows["FDR_at_3.2635"]) <= .10
    pd.DataFrame(rows).to_csv(RESULTS / "uncertain_search_budget.csv", index=False)


def main():
    expected = read_json(ROOT / "manuscript_checks.json")
    numbers = manuscript_numbers()
    table_counts = check_tables(expected["tables"])
    checked_prose = check_prose(numbers, expected["prose"])
    pixels = check_figures()
    check_uncertain_budget()
    primitive = read_json(INTERMEDIATE / "summary.json")
    free = primitive["validation_free_train"]
    (RESULTS / "benchmark_fits.json").write_text(
        json.dumps({
            "flexible_single_full": primitive["flexible_single"],
            "flexible_single_training": primitive["validation_flexible_train"],
            "free_scale_search_training": {
                "atom_weight": free["pi0"],
                **{key: free[key] for key in ("K", "null_scale", "delta1", "tau1", "loglik")},
            },
        }, indent=2), encoding="utf-8"
    )
    (RESULTS / "manuscript_numbers.json").write_text(
        json.dumps(numbers, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    receipt = {
        "manuscript": expected["manuscript"],
        "manuscript_sha256": expected["manuscript_sha256"],
        "table_rows_checked": table_counts,
        "quantities_checked_against_text": checked_prose,
        "figures_rebuilt": 8,
        "figures_matching_manuscript_pixels": pixels,
    }
    (RESULTS / "reproduction_check.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
