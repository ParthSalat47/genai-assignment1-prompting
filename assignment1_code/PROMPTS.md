# Prompts used in Assignment 1

Every strategy sends one **system** prompt and one **user** prompt to the model (Grok `grok-4.7` via the xAI API). The texts of Paper A and Paper B are the same for all strategies; only the prompt wording changes. In the templates below, `{PAPER_A_TEXT}` and `{PAPER_B_TEXT}` stand for the paper texts in [`data/`](data/).

The exact prompts sent for each pair, with the paper texts filled in, are in [`prompts_filled/`](prompts_filled/). They are also stored, together with the model's raw answer, under `prompt` in each file in [`outputs/`](outputs/).

The answer format is also enforced with a strict JSON schema (structured outputs), built in [`prompts.py`](prompts.py).

## Contents

1. [zero_shot](#1-zero_shot)
2. [few_shot](#2-few_shot)
3. [structured_comparison](#3-structured_comparison)

## 1. zero_shot

Direct instruction with the list of conflict types and the required output fields. No examples.

### System prompt

```text
You are a careful scientific reviewer. You compare two research papers and identify the main point on which they disagree. Base your answer only on the texts you are given. Answer with a single JSON object and nothing else.
```

### User prompt

```text
Below are texts from two research papers, Paper A and Paper B.

<paper_a>
{PAPER_A_TEXT}
</paper_a>

<paper_b>
{PAPER_B_TEXT}
</paper_b>

Identify the main scientific conflict between Paper A and Paper B.

Conflict types:
- contradictory_results: the studies report opposing findings for the same question.
- methodological_disagreement: differences in methods, data, or experimental setups lead to different conclusions.
- replication_failure: a later study cannot reproduce a result reported by an earlier study.
- definition_scope_mismatch: the apparent conflict comes from different definitions, populations, or conditions.
- effect_size_disagreement: both studies find an effect in the same direction but estimate very different magnitudes.
- outdated_information: a claim from an earlier paper is challenged by more recent evidence.

Return a JSON object with exactly these fields:
- "conflicting_claim": one sentence stating the main claim on which the papers disagree.
- "conflict_type": exactly one of: contradictory_results, methodological_disagreement, replication_failure, definition_scope_mismatch, effect_size_disagreement, outdated_information
- "explanation": two to four sentences explaining the disagreement.
```

### Required JSON fields

`conflicting_claim`, `conflict_type`, `explanation`

## 2. few_shot

The same instruction plus two worked examples. The example papers are invented and use conflict types (definition_scope_mismatch, effect_size_disagreement) and domains that differ from the three real pairs, so they show the format without giving away the answers.

### System prompt

```text
You are a careful scientific reviewer. You compare two research papers and identify the main point on which they disagree. Base your answer only on the texts you are given. Answer with a single JSON object and nothing else.
```

### User prompt

```text
Your task is to identify the main scientific conflict between two papers, Paper A and Paper B.

Conflict types:
- contradictory_results: the studies report opposing findings for the same question.
- methodological_disagreement: differences in methods, data, or experimental setups lead to different conclusions.
- replication_failure: a later study cannot reproduce a result reported by an earlier study.
- definition_scope_mismatch: the apparent conflict comes from different definitions, populations, or conditions.
- effect_size_disagreement: both studies find an effect in the same direction but estimate very different magnitudes.
- outdated_information: a claim from an earlier paper is challenged by more recent evidence.

Return a JSON object with exactly these fields:
- "conflicting_claim": one sentence stating the main claim on which the papers disagree.
- "conflict_type": exactly one of: contradictory_results, methodological_disagreement, replication_failure, definition_scope_mismatch, effect_size_disagreement, outdated_information
- "explanation": two to four sentences explaining the disagreement.

Here are worked examples (the example papers are invented for illustration):

<example_1>
<paper_a>
In a randomized trial of 2,400 adults aged 70 and older, daily vitamin D supplementation (2,000 IU) reduced the rate of hip fractures by 31% over three years compared with placebo. We conclude that vitamin D supplementation prevents fractures.
</paper_a>

<paper_b>
We randomized 25,000 healthy adults aged 50 and older to vitamin D (2,000 IU/day) or placebo for five years. Supplementation did not significantly lower fracture incidence (hazard ratio 0.98). Routine vitamin D supplementation is not supported for fracture prevention in the general population.
</paper_b>
<answer>
{
  "conflicting_claim": "Vitamin D supplementation reduces the risk of fractures.",
  "conflict_type": "definition_scope_mismatch",
  "explanation": "Paper A finds a large reduction in fractures, while Paper B finds no effect. However, Paper A studies adults aged 70 and older, and Paper B studies a healthier, younger general population aged 50 and older. The disagreement is therefore likely due to the different populations rather than a direct contradiction about the same group."
}
</answer>
</example_1>

<example_2>
<paper_a>
Using a cross-country panel of 60 economies, we estimate that a one percentage point increase in broadband penetration raises annual GDP growth by 0.25 percentage points.
</paper_a>

<paper_b>
Re-estimating the growth effect of broadband with firm-level data and instrumental variables, we find a positive but much smaller effect: about 0.03 percentage points of GDP growth per point of broadband penetration.
</paper_b>
<answer>
{
  "conflicting_claim": "How much broadband penetration increases GDP growth.",
  "conflict_type": "effect_size_disagreement",
  "explanation": "Both papers find that broadband raises growth, so the direction of the effect agrees. Paper A estimates an effect roughly eight times larger than Paper B. Paper B's instrumental-variable approach with firm-level data suggests Paper A's cross-country estimate may be inflated by confounding."
}
</answer>
</example_2>

Now do the same for the following pair.

<paper_a>
{PAPER_A_TEXT}
</paper_a>

<paper_b>
{PAPER_B_TEXT}
</paper_b>
```

### Required JSON fields

`conflicting_claim`, `conflict_type`, `explanation`

## 3. structured_comparison

The model first fills in each paper's main claim, evidence and setup, whether both address the same question, and how the papers relate, and only then gives the conflicting claim, type and explanation.

### System prompt

```text
You are a careful scientific reviewer. You compare two research papers and identify the main point on which they disagree. Base your answer only on the texts you are given. Answer with a single JSON object and nothing else.
```

### User prompt

```text
Below are texts from two research papers, Paper A and Paper B.

<paper_a>
{PAPER_A_TEXT}
</paper_a>

<paper_b>
{PAPER_B_TEXT}
</paper_b>

Compare the two papers step by step before you decide on the conflict. Fill in the fields in this order:

1. "paper_a_main_claim": the central finding of Paper A, in one sentence.
2. "paper_a_evidence": the data, results or numbers Paper A gives for it.
3. "paper_a_setup": Paper A's method, data, population, conditions and definitions.
4. "paper_b_main_claim": the central finding of Paper B, in one sentence.
5. "paper_b_evidence": the data, results or numbers Paper B gives for it.
6. "paper_b_setup": Paper B's method, data, population, conditions and definitions.
7. "same_question": do both papers address the same question under the same conditions? Note any difference in definitions, populations or conditions.
8. "relationship_between_papers": does Paper B try to replicate, re-analyse or critique Paper A? Do the results point in opposite directions, or the same direction with different magnitudes?

Then, using that comparison, give the final answer:
- "conflicting_claim": one sentence stating the main claim on which the papers disagree.
- "conflict_type": choose the single best-fitting type:
- contradictory_results: the studies report opposing findings for the same question.
- methodological_disagreement: differences in methods, data, or experimental setups lead to different conclusions.
- replication_failure: a later study cannot reproduce a result reported by an earlier study.
- definition_scope_mismatch: the apparent conflict comes from different definitions, populations, or conditions.
- effect_size_disagreement: both studies find an effect in the same direction but estimate very different magnitudes.
- outdated_information: a claim from an earlier paper is challenged by more recent evidence.
- "explanation": two to four sentences explaining the disagreement.

Return one JSON object containing all of these fields.
```

### Required JSON fields

`paper_a_main_claim`, `paper_a_evidence`, `paper_a_setup`, `paper_b_main_claim`, `paper_b_evidence`, `paper_b_setup`, `same_question`, `relationship_between_papers`, `conflicting_claim`, `conflict_type`, `explanation`
