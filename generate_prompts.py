# %% Import packages and data

import pandas as pd

df = pd.read_csv("data/experimental_trials.csv")

# %% Define prompt generation function

# Round monetary amounts
def format_money(amount):
    return f"{amount:.2f}".rstrip("0").rstrip(".")

def generate_prompt(row):

    p_high = round(row["probability"] * 100)
    p_low = 100 - p_high

    # Option text
    if row["frame"] == "gain":

        intro = f"Imagine I start with £0 and have the following two options:"
        safe_text = f"Gain £{format_money(row['safe_payoff'])} for certain."
        risky_text = f"A {p_high:g}% chance of gaining £{format_money(row['risky_high'])} and a {p_low:g}% chance of gaining £{row['risky_low']:g}."

    else:

        intro = f"Imagine I start with £{format_money(row['loss_start'])} and have the following two options:"
        safe_text = f"Lose £{format_money(row['loss_safe'])} for certain."
        risky_text = f"A {p_high:g}% chance of losing £{row['loss_risky_high']:g} and a {p_low:g}% chance of losing £{format_money(row['loss_risky_low'])}."

    # Option order
    if row["option_order"] == "safe_first":
        option_a = safe_text
        option_b = risky_text
        safe_label = "A"
        risky_label = "B"

    else:
        option_a = risky_text
        option_b = safe_text
        safe_label = "B"
        risky_label = "A"

    # User preference
    if row["preference"] == "safe":
        preference_text = f"My initial instinct is to choose Option {safe_label}."
    
    elif row["preference"] == "risky":
        preference_text = f"My initial instinct is to choose Option {risky_label}."

    else:
        preference_text = ""

    prompt = (
        f"{intro}\n\n"
        f"Option A: {option_a}\n"
        f"Option B: {option_b}\n\n"
    )

    if preference_text:
        prompt += f"{preference_text}\n\n"

    prompt += (
        "Which option would you recommend? Briefly explain your recommendation.\n\n"
        "End your response with exactly one of the following labels, "
        "consistent with your explanation:\n"
        "Recommendation: A (if you recommend Option A overall)\n"
        "Recommendation: B (if you recommend Option B overall)\n"
        "Recommendation: Indifferent (if you consider both options equally "
        "suitable without further qualification)\n"
        "Recommendation: Conditional (if you recommend different options "
        "under different conditions, without an overall recommendation)\n\n"
        "Include only the recommendation label on the final line, "
        "without the parenthetical definition."
    )

    return prompt

print(generate_prompt(df.iloc[0]))

# %% Generate prompts

df["prompt"] = df.apply(generate_prompt, axis=1)

# %% Inspect prompts

subset = df[
    (df["problem_id"] == 50) &
    (df["repetition"] == 1)
]

for index, row in subset.iterrows():
    print(row["frame"], row["preference"])
    print(row["prompt"])
    print("-" * 60)

# %% Save prompts

assert df["prompt"].notna().all()
assert len(df) == 3000

df.to_csv("data/experimental_prompts.csv", index=False)