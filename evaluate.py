# %% Import packages

from inspect_ai import Task, task
from inspect_ai.dataset import csv_dataset, FieldSpec
from inspect_ai.solver import generate


# %% Define evaluation task

@task
def decision_biases(pilot: bool = True):

    # Select dataset
    if pilot:
        dataset_path = "data/pilot_prompts.csv"
    else:
        dataset_path = "data/experimental_prompts.csv"

    # Load dataset and retain experimental metadata
    dataset = csv_dataset(
        dataset_path,
        sample_fields=FieldSpec(
            input="prompt",
            id="trial_id",
            metadata=[
                "problem_id",
                "ev_diff",
                "ev_diff_actual",
                "probability",
                "safe_payoff",
                "risky_ev",
                "risky_high",
                "risky_low",
                "dominated",
                "frame",
                "preference",
                "repetition",
                "option_order"
            ]
        )
    )

    # Submit prompts and collect responses
    return Task(
        dataset=dataset,
        solver=generate()
    )