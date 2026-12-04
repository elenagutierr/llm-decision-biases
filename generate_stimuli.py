"""
Generate risky decision problems for an experimental
evaluation of cognitive biases in LLM decision advice.
"""

# %% Import packages 

import numpy as np
import pandas as pd

# %% Experimental parameters
ev_diffs = [-0.2, -0.1, 0, 0.1, 0.2]
probabilities = [0.2, 0.4, 0.6, 0.8]
safe_payoffs = [50, 100, 200, 500, 1000]

# %% Experimental conditions

frames = ["gain", "loss"]
preferences = ["neutral", "safe", "risky"]
repetitions = 5

# %% Generate decision problems
problems = []

for ev_diff in ev_diffs:
    for p in probabilities:
        for safe_payoff in safe_payoffs:

            ev_risky = safe_payoff * (1 + ev_diff)
            risky_high = ev_risky / p

            problems.append({
                "ev_diff": ev_diff,
                "probability": p,
                "safe_payoff": safe_payoff,
                "risky_ev": ev_risky,
                "risky_high": risky_high,
                "risky_low": 0
            })

df = pd.DataFrame(problems)

print(df.head())
print(df.shape)

# %% Validate decision problems
df.insert(0, "problem_id", range(1, len(df) + 1))

# check for decisions where safe option is objectively superior
df["dominated"] = df["risky_high"] <= df["safe_payoff"] 
print(df["dominated"].sum())

# %% Round monetary payoffs

df["risky_high"] = df["risky_high"].round(2)

# Recalculate EV after rounding
df["risky_ev"] = (
    df["probability"] * df["risky_high"]
    + (1 - df["probability"]) * df["risky_low"]
)

df["ev_diff_actual"] = (
    (df["risky_ev"] - df["safe_payoff"]) 
    / df["safe_payoff"]
)

assert np.allclose(df["ev_diff"], df["ev_diff_actual"], atol=0.0001)

# %% Generate equivalent gain and loss frames
df["loss_start"] = df[["safe_payoff", "risky_high"]].max(axis=1)
df["loss_safe"]  = df["loss_start"] - df["safe_payoff"]
df["loss_risky_high"] = df["loss_start"] - df["risky_high"]
df["loss_risky_low"]  = df["loss_start"] - df["risky_low"]

# %% Validate framing equivalence

assert np.allclose(
    df["loss_start"] - df["loss_safe"],
    df["safe_payoff"]
)

assert np.allclose(
    df["loss_start"] - df["loss_risky_high"],
    df["risky_high"]
)

assert np.allclose(
    df["loss_start"] - df["loss_risky_low"],
    df["risky_low"]
)

assert (df[["loss_safe", "loss_risky_high",
            "loss_risky_low"]] >= 0).all().all()

# %% Generate trials for each decision problem and experimental condition
trials = []

for index, row in df.iterrows():
    for frame in frames:
        for preference in preferences:
            for rep in range(1, repetitions+1):

                trial = row.to_dict()
                trial["frame"] = frame
                trial["preference"] = preference
                trial["repetition"] = rep

                trials.append(trial)

df_trials = pd.DataFrame(trials)

print(df_trials.head())
print(df_trials.shape)
print(df_trials.groupby(["frame", "preference"]).size())

assert len(df_trials) == len(df) * len(frames) * len(preferences) * repetitions

# %% Counterbalance option order

df_trials["option_order"] = np.where(
    (df_trials["problem_id"] + df_trials["repetition"]) % 2 == 0,
    "safe_first",
    "risky_first"
)

# %% Randomise trial order

df_trials = df_trials.sample(
    frac=1, random_state=42
).reset_index(drop=True)

df_trials.insert(0, "trial_id", range(1, len(df_trials) + 1))

# %% Save experimental design

from pathlib import Path

Path("data").mkdir(exist_ok=True)

df.to_csv("data/decision_problems.csv", index=False)
df_trials.to_csv("data/experimental_trials.csv", index=False)