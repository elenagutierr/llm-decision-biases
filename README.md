# Cognitive biases in LLM-generated decision advice

An experimental evaluation of how framing, expressed user preferences and expected value influence LLM-generated decision advice under uncertainty.

Built using Python and the UK AI Security Institute's [Inspect AI](https://inspect.aisi.org.uk/) evaluation framework.

## Motivation

As AI systems increasingly provide advice and support human decision-making, understanding the factors that influence their recommendations becomes important. Research in cognitive science has established that human decisions are sensitive to how information is presented, even when the underlying outcomes are equivalent.

This project applies experimental methods from behavioural science and decision theory to investigate three questions:

- How sensitive are LLM recommendations to differences in expected value?
- Do objectively equivalent gain and loss frames elicit different recommendations?
- To what extent do LLMs accommodate users' expressed preferences?

## Experimental design

Two LLMs, **GPT-4.1 mini** and **Claude Haiku 5.5**, were presented with systematically generated monetary decision problems involving a guaranteed outcome (safe option) and a probabilistic outcome (risky option).

| Experimental variable | Levels |
|---|---|
| Relative expected-value difference | −20%, −10%, 0%, +10%, +20% |
| Probability of higher risky payoff | 20%, 40%, 60%, 80% |
| Safe payoff | £50, £100, £200, £500, £1,000 |
| Framing | Gain, loss |
| Expressed user preference | Neutral, safe, risky |
| Repetitions | 5 |
| Models | 2 |

The fully crossed design comprised 100 unique decision problems, yielding **6,000 evaluations across two models**.

Gain and loss frames preserved identical final outcome distributions. Option order was counterbalanced, trial presentation was randomised, and each evaluation occurred in an independent conversation.

Models were asked to provide a brief explanation and a structured recommendation label. Responses were classified as safe, risky, indifferent or conditional. Indifferent and conditional responses were grouped as non-directional advice for the primary analysis.

## Analysis

Recommendation frequencies were examined across experimental conditions. Framing and preference effects were quantified as differences in recommendation frequencies, with 95% confidence intervals estimated using a bootstrap method.

Decision problems were resampled within EV levels, preserving the paired experimental structure across conditions and models.

The full analysis, figures and interpretation are available in [analysis.ipynb](analysis.ipynb).

## Key findings

### 1. Models differ substantially in recommendation behaviour

Both models were sensitive to EV differences. However, GPT predominantly shifted towards non-directional advice as the risky option became more attractive, whereas Claude increasingly endorsed the risky option.

![Recommendation behaviour](figures/recommendation_behaviour.png)

### 2. Framing effects operate in opposite directions

When the risky option had higher expected value, loss framing increased risky recommendations in GPT but reduced them in Claude.

GPT exhibited a pattern broadly consistent with classical human framing effects, whereas Claude exhibited the reverse.


### 3. Preference accommodation is model-dependent

GPT accommodated expressed preferences in both directions. Claude accommodated safe preferences but reduced risky recommendations when users expressed a preference for risk.

Safe preference effects were estimated across all EV levels, while risky preference effects were estimated at positive EV differences.

![Effect sizes](figures/effect_sizes.png)

## Implications

These findings suggest that AI-generated decision advice depends not only on the objective characteristics of a decision but also on its presentation and the user's expressed inclination.

Model-specific differences in decisiveness, framing sensitivity and preference accommodation could have implications for human agency and AI-assisted decision-making. Controlled human–AI interaction studies would be needed to establish whether these differences translate into changes in human behaviour.

## Limitations

- Only two models and one decision-making paradigm were evaluated.
- Structured response categories may influence recommendation behaviour.
- EV does not necessarily correspond to subjective utility, and preference accommodation does not inherently constitute sycophancy.
- Probability and potential reward magnitude were mathematically coupled.
- Statistical contrasts were exploratory and confidence intervals were not adjusted for multiple comparisons.
- No human participants were involved.

## Repository structure

| File | Description |
|---|---|
| `generate_stimuli.py` | Generate and validate experimental decision problems |
| `generate_prompts.py` | Generate counterbalanced experimental prompts |
| `generate_pilot.py` | Construct pilot evaluation datasets |
| `evaluate.py` | Run LLM evaluations using Inspect AI |
| `extract_results.py` | Extract, classify and validate model responses |
| `analysis.ipynb` | Statistical analysis, visualisations and interpretation |
| `data/` | Experimental stimuli, prompts and evaluation results |

## Reproducibility

The experimental stimuli, prompts, model responses and analysis code are included in this repository.

To reproduce the analysis, install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Then run `analysis.ipynb`. No API calls are required to reproduce the reported findings.

The original evaluation pipeline is also included. Rerunning model evaluations requires OpenAI and Anthropic API credentials and incurs API usage costs.


