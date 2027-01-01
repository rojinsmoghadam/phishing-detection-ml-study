"""Audit the local UCI 327 CSV without fitting any models."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


TARGET = "result"
CLASS_NAMES = {-1: "phishing", 1: "legitimate"}
BASELINE_EXCLUSIONS = ["statistical_report"]
TIMING_SENSITIVE = [
    "web_traffic",
    "page_rank",
    "google_index",
    "links_pointing_to_page",
]


def profile_groups(data, columns):
    groups = data.groupby(columns, dropna=False, sort=False)[TARGET].agg(
        rows="size", distinct_labels="nunique"
    )
    repeated = groups["rows"] > 1
    conflicting = groups["distinct_labels"] > 1
    return {
        "distinct_vectors": len(groups),
        "repeated_vector_groups": int(repeated.sum()),
        "records_in_repeated_vector_groups": int(groups.loc[repeated, "rows"].sum()),
        "records_beyond_first_vector_occurrence": len(data) - len(groups),
        "conflicting_label_groups": int(conflicting.sum()),
        "records_in_conflicting_label_groups": int(groups.loc[conflicting, "rows"].sum()),
        "largest_group": int(groups["rows"].max()),
    }


def inspect_dataset(path):
    data = pd.read_csv(path, na_values=["?"])
    target = data[TARGET]
    features = data.drop(columns=TARGET)
    if data.empty or target.isna().any() or set(target.unique()) != CLASS_NAMES.keys():
        raise ValueError("Expected a nonempty dataset with both UCI labels and no missing label")

    classes = {
        str(code): {
            "meaning": label,
            "count": int(target.eq(code).sum()),
            "percent": round(100 * target.eq(code).mean(), 2),
        }
        for code, label in CLASS_NAMES.items()
    }
    screened_features = features.drop(columns=BASELINE_EXCLUSIONS)
    conservative_features = screened_features.drop(columns=TIMING_SENSITIVE)
    pairs = pd.crosstab(data["statistical_report"], target)
    return {
        "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "records": len(data),
        "predictors": features.shape[1],
        "target": TARGET,
        "classes": classes,
        "column_dtypes": data.dtypes.astype(str).to_dict(),
        "predictor_values": {
            column: sorted(int(value) for value in features[column].dropna().unique())
            for column in features
        },
        "missing_values": int(data.isna().sum().sum()),
        "missing_by_column": data.isna().sum().to_dict(),
        "exact_duplicates": {
            "distinct_records": len(data.drop_duplicates()),
            "records_beyond_first_occurrence": int(data.duplicated().sum()),
            "records_in_duplicate_groups": int(data.duplicated(keep=False).sum()),
        },
        "predictor_groups": {
            "all_predictors": profile_groups(data, list(features)),
            "without_statistical_report": profile_groups(data, list(screened_features)),
            "without_statistical_report_and_timing_sensitive_features": profile_groups(
                data, list(conservative_features)
            ),
        },
        "predictors_equal_to_target_or_sign_flip": [
            column
            for column in features
            if features[column].eq(target).all() or features[column].eq(-target).all()
        ],
        "statistical_report_by_target": {
            str(value): {str(code): int(count) for code, count in row.items()}
            for value, row in pairs.iterrows()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv", nargs="?", type=Path, default=Path(__file__).parent / "data" / "uci-327.csv"
    )
    print(json.dumps(inspect_dataset(parser.parse_args().csv), indent=2))
