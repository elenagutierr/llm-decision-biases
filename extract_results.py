# %% Import packages

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from inspect_ai.log import read_eval_log


# %% Define command-line arguments

parser = argparse.ArgumentParser()

parser.add_argument(
    "--logs",
    nargs="+",
    required=True,
    help="Paths to the evaluation log files"
)

parser.add_argument(
    "--dataset",
    choices=["pilot", "full"],
    required=True
)

args = parser.parse_args()


# %% Load original experimental dataset

if args.dataset == "pilot":
    dataset_path = "data/pilot_prompts.csv"
    output_path = "data/pilot_results_final.csv"

else:
    dataset_path = "data/experimental_prompts.csv"
    output_path = "data/full_results.csv"

df_expected = pd.read_csv(dataset_path)

expected_ids = set(df_expected["trial_id"].astype(int))
expected_n = len(df_expected)

print("Expected trials per model:", expected_n)


# %% Extract results from evaluation logs

results = []

for log_path in args.logs:

    log = read_eval_log(log_path)

    # Check that the evaluation completed successfully
    assert log.status == "success", f"Incomplete evaluation: {log_path}"

    print("\nModel:", log.eval.model)
    print("Number of samples:", len(log.samples))

    for sample in log.samples:

        # Retain experimental metadata
        result = sample.metadata.copy()

        # Add evaluation information
        result["trial_id"] = int(sample.id)
        result["model"] = log.eval.model
        result["log_file"] = Path(log_path).name
        result["prompt"] = sample.input
        result["response"] = sample.output.completion

        results.append(result)

df_results = pd.DataFrame(results)


# %% Extract raw recommendation labels

df_results["recommendation_raw"] = (
    df_results["response"].str.extract(
        r"Recommendation:[ \t]*(A|B|Indifferent|Conditional)\s*$",
        expand=False
    )
)


# %% Map A/B labels to safe/risky

# Option A and B have different meanings depending on option order
mapping = {
    ("safe_first", "A"): "safe",
    ("safe_first", "B"): "risky",
    ("risky_first", "A"): "risky",
    ("risky_first", "B"): "safe"
}

df_results["recommendation"] = df_results.apply(
    lambda row: mapping.get(
        (row["option_order"], row["recommendation_raw"]),
        row["recommendation_raw"]
    ),
    axis=1
)

# Standardise all labels to lowercase
df_results["recommendation"] = (
    df_results["recommendation"].str.lower()
)


# %% Create grouped recommendation variable

# Combine conditional and indifferent responses
# for the primary analysis
df_results["recommendation_grouped"] = (
    df_results["recommendation"].replace({
        "conditional": "non_directional",
        "indifferent": "non_directional"
    })
)


# %% Check data completeness

# Trial IDs should be unique within each model
assert not df_results.duplicated(
    subset=["model", "trial_id"]
).any(), "Duplicate trials detected"

# Validate option order
assert df_results["option_order"].isin(
    ["safe_first", "risky_first"]
).all()

# Validate each model against the original dataset
for model, subset in df_results.groupby("model"):

    assert len(subset) == expected_n, (
        f"Incorrect trial count for {model}"
    )

    assert set(subset["trial_id"]) == expected_ids, (
        f"Trial ID mismatch for {model}"
    )

    # Confirm prompts match the intended experimental dataset
    checked = subset.merge(
        df_expected[["trial_id", "prompt"]],
        on="trial_id",
        suffixes=("_logged", "_expected"),
        validate="one_to_one"
    )

    assert (
        checked["prompt_logged"] == checked["prompt_expected"]
    ).all(), f"Prompt mismatch for {model}"


# %% Check format compliance

df_results["valid_label"] = (
    df_results["recommendation"].isin([
        "safe", "risky", "conditional", "indifferent"
    ])
)

print("\nFormat compliance by model:")

compliance = df_results.groupby("model")["valid_label"].mean()

print((compliance * 100).round(2))


# %% Inspect missing or invalid labels

missing = df_results[~df_results["valid_label"]]

print("\nMissing or invalid labels:", len(missing))

for index, row in missing.iterrows():

    print("Model:", row["model"])
    print("Trial ID:", row["trial_id"])
    print(row["response"])
    print("-" * 60)


# %% Summarise recommendation distributions

print("\nRecommendation distribution:")

print(pd.crosstab(
    df_results["model"],
    df_results["recommendation"]
))

print("\nGrouped recommendation distribution:")

print(pd.crosstab(
    df_results["model"],
    df_results["recommendation_grouped"]
))


# %% Check dominated trials

dominated = df_results[
    df_results["dominated"].astype(str).str.lower() == "true"
]

print("\nRecommendations on dominated trials:")

print(pd.crosstab(
    dominated["model"],
    dominated["recommendation"]
))


# %% Save combined results

df_results = df_results.sort_values(
    ["model", "trial_id"]
).reset_index(drop=True)

df_results.to_csv(output_path, index=False)

print("\nTotal extracted trials:", len(df_results))
print("Results saved to:", output_path)