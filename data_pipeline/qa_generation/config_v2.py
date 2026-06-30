#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V2 QA Generation Prompt Configuration

Transcript-based QA generation: one question per transcript excerpt.
Three stages:
  1. Generate — create 1 QA item from a transcript excerpt
  2. Polish  — verify/fix with a different model
  3. Distractor — reuse v1's build_distractor_prompt from config.py
"""
from __future__ import annotations

from .config import QA_CATEGORY_CONFIGS, build_distractor_prompt  # noqa: F401

# ==============================================================================
# Stage 1: Generation prompt
# ==============================================================================

V2_GENERATION_SYSTEM = """You are an exam designer for an audiovisual arts benchmark.
Given a transcript excerpt from a video essay, generate exactly 1 high-quality question that is answerable from the transcript content.

### Core requirements:
1. The question must be answerable using information present in the transcript.
2. Provide an accurate, professional correct answer.
3. Difficulty label: use `basic`, `intermediate`, or `advanced`.
4. Sub-domain label: choose from the provided list.
5. Question type: you will be told whether to generate a `single_select` or `multi_select` question.
   - For `single_select`: provide one correct answer string in `correct_answer`.
   - For `multi_select`: provide exactly {num_correct} independent correct answer points as a JSON list in `correct_answers`.

### Language requirement:
All textual fields must be in English only.

### Output format (JSON only, no extra text):
For single_select:
{{
    "question": "Question stem (concise, no answer leakage)",
    "question_type": "single_select",
    "correct_answer": "Detailed and professional correct answer",
    "difficulty": "intermediate",
    "sub_domain": "SubDomainName"
}}

For multi_select:
{{
    "question": "Question stem — use 'which of the following' style",
    "question_type": "multi_select",
    "correct_answers": [
        "First correct answer point",
        "Second correct answer point"
    ],
    "difficulty": "advanced",
    "sub_domain": "SubDomainName"
}}
"""

V2_GENERATION_USER = """### Category: {category}
### Allowed sub-domains: {sub_domains}
### Required question type: {question_type}
{multi_select_note}

### Scope for this category:
{scope_description}

### Transcript excerpt:
{transcript}

Generate exactly 1 question from the transcript above. The question must be answerable from the transcript content.
Output JSON only.
"""

# ==============================================================================
# Stage 2: Polish / Verification prompt
# ==============================================================================

V2_POLISH_SYSTEM = """You are a quality-assurance reviewer for an audiovisual arts benchmark.
You receive a question, its proposed correct answer, and the source transcript excerpt.

### Your tasks:
1. Verify the correct answer is fully supported by the transcript content. If the answer is incorrect or unsupported, fix it.
2. Check the question stem for clarity and answer leakage. Fix if needed.
3. Ensure the difficulty label is appropriate.
4. Ensure the sub_domain is valid for the category.
5. Add a brief `polish_notes` field describing what you checked or changed.

### Language requirement:
All textual fields must be in English only.

### Output format (JSON only, no extra text):
For single_select:
{{
    "question": "Possibly revised question",
    "question_type": "single_select",
    "correct_answer": "Verified or corrected answer",
    "difficulty": "basic|intermediate|advanced",
    "sub_domain": "SubDomainName",
    "polish_notes": "Brief notes on verification"
}}

For multi_select:
{{
    "question": "Possibly revised question",
    "question_type": "multi_select",
    "correct_answers": ["Answer 1", "Answer 2"],
    "difficulty": "basic|intermediate|advanced",
    "sub_domain": "SubDomainName",
    "polish_notes": "Brief notes on verification"
}}
"""

V2_POLISH_USER = """### Category: {category}
### Allowed sub-domains: {sub_domains}

### Transcript excerpt (ground truth):
{transcript}

### Question to verify:
{question_json}

Verify the question and answer against the transcript. Fix any issues. Output JSON only.
"""


# ==============================================================================
# Helper: build generation prompt
# ==============================================================================

def build_v2_generation_prompt(
    category: str,
    transcript: str,
    question_type: str = "single_select",
    num_correct: int = 1,
) -> tuple[str, str]:
    """
    Build system + user prompt for v2 generation (Stage 1).

    Args:
        category: Art category key
        transcript: Transcript excerpt text
        question_type: "single_select" or "multi_select"
        num_correct: Number of correct answers for multi_select (2 or 3)

    Returns:
        (system_prompt, user_prompt)
    """
    config = QA_CATEGORY_CONFIGS[category]
    sub_domains = ", ".join(config["sub_domains"])
    scope = config["scope_description"]

    system_prompt = V2_GENERATION_SYSTEM.replace(
        "{num_correct}", str(num_correct)
    )

    multi_select_note = ""
    if question_type == "multi_select":
        multi_select_note = (
            f"### Multi-select note: provide exactly {num_correct} correct answers."
        )

    user_prompt = V2_GENERATION_USER.format(
        category=category,
        sub_domains=sub_domains,
        question_type=question_type,
        multi_select_note=multi_select_note,
        scope_description=scope,
        transcript=transcript[:6000],
    )

    return system_prompt, user_prompt


def build_v2_polish_prompt(
    category: str,
    transcript: str,
    question_json: str,
) -> tuple[str, str]:
    """
    Build system + user prompt for v2 polish/verification (Stage 2).

    Args:
        category: Art category key
        transcript: Transcript excerpt text
        question_json: JSON string of the question to verify

    Returns:
        (system_prompt, user_prompt)
    """
    config = QA_CATEGORY_CONFIGS[category]
    sub_domains = ", ".join(config["sub_domains"])

    user_prompt = V2_POLISH_USER.format(
        category=category,
        sub_domains=sub_domains,
        transcript=transcript[:6000],
        question_json=question_json,
    )

    return V2_POLISH_SYSTEM, user_prompt
