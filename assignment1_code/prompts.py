"""Prompting strategies for detecting the conflict between two papers.

Every strategy receives exactly the same Paper A / Paper B texts; only the
prompt wording changes. Each strategy returns (system_prompt, user_prompt)
and the JSON schema the model's answer must follow.
"""

CONFLICT_TYPES = [
    "contradictory_results",
    "methodological_disagreement",
    "replication_failure",
    "definition_scope_mismatch",
    "effect_size_disagreement",
    "outdated_information",
]

CONFLICT_TYPE_DEFINITIONS = """\
- contradictory_results: the studies report opposing findings for the same question.
- methodological_disagreement: differences in methods, data, or experimental setups lead to different conclusions.
- replication_failure: a later study cannot reproduce a result reported by an earlier study.
- definition_scope_mismatch: the apparent conflict comes from different definitions, populations, or conditions.
- effect_size_disagreement: both studies find an effect in the same direction but estimate very different magnitudes.
- outdated_information: a claim from an earlier paper is challenged by more recent evidence."""

SYSTEM_PROMPT = (
    "You are a careful scientific reviewer. You compare two research papers "
    "and identify the main point on which they disagree. Base your answer "
    "only on the texts you are given. Answer with a single JSON object and "
    "nothing else."
)

# The three fields the assignment requires in every answer.
BASE_PROPERTIES = {
    "conflicting_claim": {"type": "string"},
    "conflict_type": {"type": "string", "enum": CONFLICT_TYPES},
    "explanation": {"type": "string"},
}


def _schema(extra_properties=None, extra_required=()):
    props = dict(extra_properties or {})
    props.update(BASE_PROPERTIES)
    return {
        "type": "object",
        "properties": props,
        "required": list(extra_required) + list(BASE_PROPERTIES),
        "additionalProperties": False,
    }


def _papers_block(paper_a_text, paper_b_text):
    return (
        "<paper_a>\n" + paper_a_text.strip() + "\n</paper_a>\n\n"
        "<paper_b>\n" + paper_b_text.strip() + "\n</paper_b>"
    )


OUTPUT_INSTRUCTIONS = f"""\
Return a JSON object with exactly these fields:
- "conflicting_claim": one sentence stating the main claim on which the papers disagree.
- "conflict_type": exactly one of: {", ".join(CONFLICT_TYPES)}
- "explanation": two to four sentences explaining the disagreement."""


# ---------------------------------------------------------------------------
# Strategy 1: zero-shot, direct instruction
# ---------------------------------------------------------------------------
def zero_shot(paper_a_text, paper_b_text):
    user = f"""Below are texts from two research papers, Paper A and Paper B.

{_papers_block(paper_a_text, paper_b_text)}

Identify the main scientific conflict between Paper A and Paper B.

Conflict types:
{CONFLICT_TYPE_DEFINITIONS}

{OUTPUT_INSTRUCTIONS}"""
    return SYSTEM_PROMPT, user, _schema()


# ---------------------------------------------------------------------------
# Strategy 2: few-shot, with worked examples
# The examples are INVENTED for illustration and deliberately use conflict
# types and domains that differ from the three real pairs, so the examples do
# not hand the model the answers.
# ---------------------------------------------------------------------------
FEW_SHOT_EXAMPLES = [
    {
        "paper_a": (
            "In a randomized trial of 2,400 adults aged 70 and older, daily "
            "vitamin D supplementation (2,000 IU) reduced the rate of hip "
            "fractures by 31% over three years compared with placebo. We "
            "conclude that vitamin D supplementation prevents fractures."
        ),
        "paper_b": (
            "We randomized 25,000 healthy adults aged 50 and older to vitamin D "
            "(2,000 IU/day) or placebo for five years. Supplementation did not "
            "significantly lower fracture incidence (hazard ratio 0.98). "
            "Routine vitamin D supplementation is not supported for "
            "fracture prevention in the general population."
        ),
        "answer": {
            "conflicting_claim": "Vitamin D supplementation reduces the risk of fractures.",
            "conflict_type": "definition_scope_mismatch",
            "explanation": (
                "Paper A finds a large reduction in fractures, while Paper B "
                "finds no effect. However, Paper A studies adults aged 70 and "
                "older, and Paper B studies a healthier, younger general "
                "population aged 50 and older. The disagreement is therefore "
                "likely due to the different populations rather than a direct "
                "contradiction about the same group."
            ),
        },
    },
    {
        "paper_a": (
            "Using a cross-country panel of 60 economies, we estimate that a "
            "one percentage point increase in broadband penetration raises "
            "annual GDP growth by 0.25 percentage points."
        ),
        "paper_b": (
            "Re-estimating the growth effect of broadband with firm-level data "
            "and instrumental variables, we find a positive but much smaller "
            "effect: about 0.03 percentage points of GDP growth per point of "
            "broadband penetration."
        ),
        "answer": {
            "conflicting_claim": "How much broadband penetration increases GDP growth.",
            "conflict_type": "effect_size_disagreement",
            "explanation": (
                "Both papers find that broadband raises growth, so the direction "
                "of the effect agrees. Paper A estimates an effect roughly eight "
                "times larger than Paper B. Paper B's instrumental-variable "
                "approach with firm-level data suggests Paper A's cross-country "
                "estimate may be inflated by confounding."
            ),
        },
    },
]


def few_shot(paper_a_text, paper_b_text):
    import json

    examples = []
    for i, ex in enumerate(FEW_SHOT_EXAMPLES, start=1):
        examples.append(
            f"<example_{i}>\n"
            f"{_papers_block(ex['paper_a'], ex['paper_b'])}\n"
            f"<answer>\n{json.dumps(ex['answer'], indent=2)}\n</answer>\n"
            f"</example_{i}>"
        )
    examples_text = "\n\n".join(examples)

    user = f"""Your task is to identify the main scientific conflict between two papers, Paper A and Paper B.

Conflict types:
{CONFLICT_TYPE_DEFINITIONS}

{OUTPUT_INSTRUCTIONS}

Here are worked examples (the example papers are invented for illustration):

{examples_text}

Now do the same for the following pair.

{_papers_block(paper_a_text, paper_b_text)}"""
    return SYSTEM_PROMPT, user, _schema()


# ---------------------------------------------------------------------------
# Strategy 3: structured comparison of the evidence before the verdict
# The model must first lay out each paper's claim, evidence and setup, then
# compare them, and only then classify the conflict.
# ---------------------------------------------------------------------------
STRUCTURED_EXTRA = {
    "paper_a_main_claim": {"type": "string"},
    "paper_a_evidence": {"type": "string"},
    "paper_a_setup": {"type": "string"},
    "paper_b_main_claim": {"type": "string"},
    "paper_b_evidence": {"type": "string"},
    "paper_b_setup": {"type": "string"},
    "same_question": {"type": "string"},
    "relationship_between_papers": {"type": "string"},
}


def structured_comparison(paper_a_text, paper_b_text):
    user = f"""Below are texts from two research papers, Paper A and Paper B.

{_papers_block(paper_a_text, paper_b_text)}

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
{CONFLICT_TYPE_DEFINITIONS}
- "explanation": two to four sentences explaining the disagreement.

Return one JSON object containing all of these fields."""
    extra_required = list(STRUCTURED_EXTRA)
    return SYSTEM_PROMPT, user, _schema(STRUCTURED_EXTRA, extra_required)


STRATEGIES = {
    "zero_shot": zero_shot,
    "few_shot": few_shot,
    "structured_comparison": structured_comparison,
}
