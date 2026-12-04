# %% Import packages and data

import pandas as pd

df = pd.read_csv("data/experimental_prompts.csv")

random_seed = 42

# %% Reproduce original pilot selection

unique_problems = df.drop_duplicates(subset="problem_id")

pilot_problems = unique_problems.groupby("ev_diff").sample(
    n=2,
    random_state=random_seed
)

df_original = df[
    (df["problem_id"].isin(pilot_problems["problem_id"])) &
    (df["repetition"] == 1)
].copy()

# %% Identify remaining decision problems

remaining = df[
    (~df["problem_id"].isin(pilot_problems["problem_id"])) &
    (df["repetition"] == 1)
].drop_duplicates(subset="problem_id")

# %% Select additional equal-EV problems

# Favour risky-first trials to reduce option-order imbalance
equal_ev = remaining[
    (remaining["ev_diff"] == 0) &
    (remaining["option_order"] == "risky_first")
].sample(n=4, random_state=random_seed)

# %% Select dominated problems

dominated = remaining[
    remaining["dominated"] == True
].sample(n=2, random_state=random_seed)

# %% Extract additional trials

additional_ids = pd.concat([
    equal_ev["problem_id"],
    dominated["problem_id"]
])

df_additional = df[
    (df["problem_id"].isin(additional_ids)) &
    (df["repetition"] == 1)
].copy()

# %% Combine original and additional trials

df_pilot = pd.concat(
    [df_original, df_additional],
    ignore_index=True
)

# Randomise trial order
df_pilot = df_pilot.sample(
    frac=1,
    random_state=random_seed
).reset_index(drop=True)

# %% Validate pilot

print("Total trials:", len(df_pilot))
print("Unique problems:", df_pilot["problem_id"].nunique())

print("\nEV distribution:")
print(df_pilot["ev_diff"].value_counts().sort_index())

print("\nOption order:")
print(df_pilot["option_order"].value_counts())

print("\nDominated trials:", df_pilot["dominated"].sum())

assert len(df_pilot) == 96
assert df_pilot["problem_id"].nunique() == 16
assert df_pilot["trial_id"].is_unique
assert df_pilot["dominated"].sum() == 12

# %% Save revised pilot

df_pilot.to_csv("data/pilot_prompts.csv", index=False)