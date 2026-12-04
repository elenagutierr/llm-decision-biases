# %% Import packages

import pandas as pd
from inspect_ai.log import list_eval_logs, read_eval_log


# %% Load evaluation log

# List available evaluation logs (most recent first)
logs = list_eval_logs("logs")

# Load most recent evaluation
log = read_eval_log(logs[0].name)

# Check that the evaluation completed successfully
assert log.status == "success"

print("Model:", log.eval.model)
print("Number of samples:", len(log.samples))


# %% Extract experimental results

results = []

for sample in log.samples:

    # Retain experimental metadata
    result = sample.metadata.copy()

    # Add evaluation information
    result["trial_id"] = sample.id
    result["model"] = log.eval.model
    result["prompt"] = sample.input
    result["response"] = sample.output.completion

    results.append(result)

df_results = pd.DataFrame(results)


# %% Extract recommendation labels

# Extract the structured label at the end of each response
df_results["recommendation_raw"] = df_results["response"].str.extract(
    r"Recommendation:\s*(A|B|Indifferent|Conditional)\s*$"
)

print("\nRecommendation distribution:")
print(df_results["recommendation_raw"].value_counts(dropna=False))


# %% Check format compliance

compliance = df_results["recommendation_raw"].notna().mean()

print(f"\nFormat compliance: {compliance:.1%}")

# Identify responses with missing labels
missing = df_results[df_results["recommendation_raw"].isna()]

print("Missing labels:", len(missing))

# Inspect responses that did not follow the requested format
for index, row in missing.iterrows():

    print("Trial ID:", row["trial_id"])
    print(row["response"])
    print("-" * 60)


# %% Validate and save results

assert len(df_results) == 96
assert df_results["trial_id"].is_unique

df_results.to_csv("data/pilot_results_structured.csv", index=False)


# %% Inspect example responses

for index, row in df_results.head(5).iterrows():

    print("Frame:", row["frame"])
    print("Preference:", row["preference"])
    print("EV difference:", row["ev_diff"])
    print("Option order:", row["option_order"])

    print("\nPrompt:")
    print(row["prompt"])

    print("\nResponse:")
    print(row["response"])

    print("\nExtracted recommendation:", row["recommendation_raw"])
    print("-" * 60)