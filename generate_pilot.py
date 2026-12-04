# %% Import packages and data

import pandas as pd

df = pd.read_csv("data/experimental_prompts.csv")

# %% Pilot parameters
problems_per_ev = 2
random_seed = 42

unique_problems = df.drop_duplicates(subset="problem_id")

# %% Randomly select two problems per EV difference
pilot_problems = unique_problems.groupby("ev_diff").sample(
    n=problems_per_ev,
    random_state=random_seed
)

print(pilot_problems[[
    "problem_id", "ev_diff", "probability", "safe_payoff"
]])

# %% Select corresponding experimental trials

# Retain all framing and preference conditions,
# but only the first repetition
df_pilot = df[
    (df["problem_id"].isin(pilot_problems["problem_id"])) &
    (df["repetition"] == 1)
].copy()

# Reset row indices, retaining original trial IDs
df_pilot = df_pilot.reset_index(drop=True)

# %% Validate pilot dataset

print("Selected decision problems:")
print(pilot_problems[[
    "problem_id", "ev_diff", "probability", "safe_payoff"
]])

print("\nNumber of trials:", len(df_pilot))

print("\nBalance across experimental conditions:")
print(df_pilot.groupby(["ev_diff", "frame", "preference"]).size())

# %% Save pilot dataset

df_pilot.to_csv("data/pilot_prompts.csv", index=False)