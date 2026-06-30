#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V3 Pipeline Prompt Configuration

Intent-Understanding QA generation from transcriptions.
"Find the answer first, then craft the question."

Stages:
  1. Segment Selection   — identify examinable transcript passages
  2. Answer Extraction   — distill core analytical insight per segment
  3. Clip Extraction     — ffmpeg + ID assignment (no LLM)
  4. Question Generation — reverse-engineer question from GT answer
  5. Hardening (5a) + Distractor Generation (5b)
  6. Vision-Text Alignment Judge — verify question matches video content

Models are rotated randomly for generation; judgment uses JUDGE_MODEL.
"""
from __future__ import annotations

from typing import Tuple

# ==============================================================================
# Constants
# ==============================================================================

CATEGORY_SHORT = {
    "cinematic_arts": "cin",
    "static_visual_arts": "vis",
    "stage_performing_arts": "stg",
    "game_arts": "gam",
}

INTENT_TYPES = [
    "causal_analysis",
    "comparative_argument",
    "interpretive_judgment",
    "technique_rationale",
    "aesthetic_evaluation",
    "interaction_prediction",
    "future_speculation",
]

ANSWER_DEPTHS = ["surface", "analytical", "integrative"]

MODELS = ["claude-sonnet-4-6", "gpt-5.4", "gemini-3.1-pro-preview"]

JUDGE_MODEL = "gpt-5.4"

# ==============================================================================
# Category-specific guidance — Stage 1 (Segment Selection)
# ==============================================================================

STAGE1_GUIDANCE = {
    "cinematic_arts": """\
Focus on segments where the narrator:
- Explains WHY a specific visual/auditory technique produces its effect on the audience
- Draws cause-effect links between creative choices and narrative/emotional outcomes
- Compares approaches across different works to reveal underlying principles
- Analyzes the multi-layered function of a technique (e.g., how a camera movement \
simultaneously establishes space, reveals character, and builds tension)
Avoid segments that merely name or identify techniques without explaining their purpose.""",

    "static_visual_arts": """\
Focus on segments where the narrator:
- Analyzes WHY a composition/color/lighting choice achieves its expressive effect
- Connects formal artistic elements to interpretive meaning or historical context
- Compares works, schools, or periods to articulate distinguishing principles
- Explains the artist's or photographer's decision-making process and its visual logic
Avoid segments that simply describe what is depicted without analyzing artistic intent.""",

    "stage_performing_arts": """\
Focus on segments where the narrator:
- Explains the dramatic FUNCTION of staging, lighting, or performance choices
- Analyzes how physical/spatial choices embody thematic meaning
- Compares different directorial interpretations of the same material
- Discusses how performer physicality and vocal choices serve character construction
Avoid segments that describe plot events without analyzing their theatrical execution.""",

    "game_arts": """\
Focus on segments where the narrator:
- Explains how visual design ANTICIPATES and GUIDES player behavior or emotional response
- Analyzes environmental storytelling: how visual elements communicate narrative without text
- Discusses the relationship between rendering technology and aesthetic experience
- Compares art-direction strategies across games to reveal design philosophies
- ESPECIALLY VALUABLE: segments that predict how a player would react to a design choice,
  or speculate about future directions in game visual technology and aesthetics
Avoid segments that describe gameplay mechanics without connecting them to visual intent.""",
}

# ==============================================================================
# Category-specific framing — Stage 2 (Answer Extraction)
# ==============================================================================

STAGE2_FRAMING = {
    "cinematic_arts": """\
Frame the answer around the EFFECT and PURPOSE of the visual/auditory approach.
Instead of "The director uses a tracking shot to...", write "The visual approach \
creates a sense of... by gradually revealing... which serves to...\"""",

    "static_visual_arts": """\
Frame the answer around the REASONING behind artistic choices.
Instead of "The artist uses complementary colors", write "The color relationship \
creates visual tension that reinforces the work's thematic contrast between...\"""",

    "stage_performing_arts": """\
Frame the answer around the DRAMATIC FUNCTION of choices.
Instead of "The lighting shifts from warm to cool", write "The environmental \
transition communicates a shift in emotional register from... to...\"""",

    "game_arts": """\
Frame the answer around PLAYER EXPERIENCE INTENT and DESIGN PHILOSOPHY.
Instead of "The game uses cel-shading", write "The visual style choice prioritizes \
readability and emotional expressiveness over photorealism, which serves the \
gameplay experience by..."
For interaction prediction: frame as "A viewer/player encountering this would..."
For future speculation: frame as "The emerging approach discussed suggests that...\"""",
}

# ==============================================================================
# Category-specific question guidance — Stage 4 (Question Generation)
# ==============================================================================

STAGE4_GUIDANCE = {
    "cinematic_arts": """\
Design questions that test understanding of:
- The PURPOSE behind a visual/auditory approach (not identification of the approach itself)
- Cause-effect chains: visual choice -> audience response -> narrative meaning
- Why one approach was chosen over alternatives in a specific context
- How multiple visual elements interact to produce a unified effect
Example: "What does the analysis in this segment identify as the primary function \
of the visual strategy demonstrated?\"""",

    "static_visual_arts": """\
Design questions that test understanding of:
- The REASONING behind compositional, chromatic, or tonal choices
- How formal elements serve expressive or communicative goals
- What distinguishes one artistic approach from another at a conceptual level
- The relationship between technique and meaning in visual art
Example: "According to the analysis presented, what principle underlies the \
spatial organization visible in this segment?\"""",

    "stage_performing_arts": """\
Design questions that test understanding of:
- The DRAMATIC FUNCTION of design and performance choices
- How physical/spatial/environmental elements embody thematic meaning
- The interpretive strategy behind a particular approach to the material
- Cross-production reasoning about why different approaches yield different effects
Example: "What dramatic purpose does the analysis attribute to the spatial \
and environmental choices visible in this segment?\"""",

    "game_arts": """\
Design questions that test understanding of:
- The DESIGN INTENT behind visual choices and how they shape player experience
- Environmental storytelling: what the visual design communicates without words
- How technology choices serve aesthetic and experiential goals

ADDITIONALLY, for this category, include these special question types:

INTERACTION PREDICTION (~20% of game_arts questions):
- "Based on the design philosophy discussed, what would a viewer/player most \
likely experience when encountering this visual environment?"
- "What behavioral response does the visual strategy described aim to produce?"
- Test whether the model can predict player reactions from design intent analysis

FUTURE SPECULATION (~10% of game_arts questions):
- "What does the analysis suggest about how this visual approach might evolve?"
- "According to the discussion, what emerging factor is most likely to transform \
this aspect of visual experience?"
- Test whether the model can reason about technological/aesthetic trajectories

Example standard: "What is the primary experiential goal of the visual approach \
described in this segment?"
Example prediction: "Based on the design principles discussed, what would be \
the most likely first reaction of someone encountering this environment?"
Example speculation: "What factor does the analysis identify as most likely to \
reshape how this type of visual experience is created?\"""",
}

# ==============================================================================
# Stage 1: Segment Selection — Prompt Templates
# ==============================================================================

STAGE1_SYSTEM = """\
You are a video content analysis expert. Your task is to identify transcript passages \
from video essays that contain examinable insights — segments where the speaker \
communicates deep analysis, reasoned arguments, or interpretive judgments that would \
require watching the video to fully understand.

A strong candidate segment must satisfy ALL of the following:
1. Contains an explicit opinion, analysis, causal explanation, or interpretive argument \
(not mere factual description or surface narration)
2. Conveys the speaker's reasoning process, evaluative stance, or analytical framework
3. Requires both audio AND visual context to fully grasp (the spoken words alone are \
insufficient without seeing what is being discussed)
4. Has sufficient depth and specificity to support a discriminating multiple-choice question
5. Analyzes the *intent behind* what is shown on screen, not just what is visible

Reject segments that are:
- Pure transitions ("Next, let's look at...")
- Simple factual enumerations ("This has three features: A, B, C")
- Repetitions of previously stated content
- Too short (< 15 seconds) or too long (> 120 seconds)
- Surface-level descriptions without analytical depth

{category_specific_guidance}"""

STAGE1_USER = """\
Below is the complete timestamped transcription of a video essay in the category: {category}.

Transcription:
{transcript_with_timestamps}

Select 3-8 segments that are best suited as answer sources for challenging questions.
Return JSON array, each item containing:
- start_time: start time (seconds)
- end_time: end time (seconds)
- transcript_segment: the corresponding transcription text
- reason: one sentence explaining why this segment qualifies (in English)
- intent_type: one of "causal_analysis", "comparative_argument", "interpretive_judgment", \
"technique_rationale", "aesthetic_evaluation", "interaction_prediction", "future_speculation\""""

# ==============================================================================
# Stage 2: Answer Extraction — Prompt Templates
# ==============================================================================

STAGE2_SYSTEM = """\
You are a content analyst specializing in extracting the core analytical insight from \
video essay segments. Your task is to distill each segment's central argument or \
judgment into a precise, self-contained answer.

Requirements:
1. The answer must accurately capture the speaker's CORE analytical point or judgment \
— not peripheral details or setup context.
2. Keep the answer precise (1-3 sentences) but include the specific reasoning or evidence \
that makes it non-trivial.
3. DO NOT use any of the following terms in the answer:
   - film, movie, scene, shot, frame, footage, clip
   - stage, theatre, performance, act, rehearsal
   - director, actor, cinematographer, editor
   - camera, lens, angle, tracking, dolly, zoom, pan
   - lighting rig, spotlight, gel, dimmer
   Instead, use neutral phrasing: "in this segment", "the content shows", \
"the analysis demonstrates", "the visual approach"
4. Write from a comprehension perspective — what a viewer who understood the video \
would conclude.
5. Classify the answer depth:
   - "surface": identifies what is happening
   - "analytical": explains why/how something works
   - "integrative": connects multiple elements into a higher-order insight
   Prefer "analytical" and "integrative" answers. Discard "surface" level.

{category_specific_framing}"""

STAGE2_USER = """\
Segment details:
- Time range: {start_time}s - {end_time}s
- Category: {category}
- Transcription: {transcript_segment}
- Selection reason: {reason}
- Intent type: {intent_type}

Extract the core answer. Return JSON:
- answer: distilled answer text (1-3 sentences, no domain-specific production terminology)
- core_intent: one sentence summarizing the core intent
- requires_visual: boolean
- answer_depth: "surface" | "analytical" | "integrative\""""

# ==============================================================================
# Stage 4: Question Generation — Prompt Templates
# ==============================================================================

STAGE4_SYSTEM = """\
You are an elite exam designer. Your task is to reverse-engineer a high-quality \
question from a given correct answer. The question must test deep comprehension \
of video content — specifically, the viewer's understanding of intent, reasoning, \
and analytical meaning.

Question Design Principles:
1. The question must test "understanding of intent after watching the video", \
NOT surface-level information recall.
2. The question must be unanswerable from common knowledge alone — watching \
the video (both visuals and audio) must be necessary.
3. ABSOLUTELY DO NOT use any of these terms in the question text:
   film, movie, scene, shot, camera, lens, angle, tracking, dolly, zoom, pan,
   stage, theatre, director, actor, cinematographer, lighting rig, spotlight,
   editing, cut, montage, sequence, close-up, wide shot, score, soundtrack
   INSTEAD USE: "this segment", "the content", "the visual approach", \
"what is shown", "the analysis presented", "the demonstration"
4. Question focus areas:
   - What point or argument is being communicated?
   - What is the deeper meaning or purpose behind what is shown?
   - Why is the content presented in this particular way?
   - What is the core analytical insight?
5. Difficulty: aim for intermediate-to-advanced. The question should require \
genuine comprehension, not be solvable by elimination.
6. Precision: the question must have exactly one unambiguous correct interpretation \
(for single-select) or exactly {num_correct} correct aspects (for multi-select).

{category_specific_question_guidance}"""

STAGE4_USER = """\
Design a {question_type} question (with {num_options} options, {num_correct} correct) \
based on the following ground-truth answer.

Correct Answer (GT):
{answer}

Core Intent:
{core_intent}

Transcript (reference):
{transcript_segment}

Time range: {start_time}s - {end_time}s
Category: {category}

Return JSON:
- question: question text (NO production terminology)
- question_type: "{question_type}"
- correct_answer: refined correct answer text (single_select) \
OR correct_answers: list of {num_correct} correct answer points (multi_select)
- difficulty: "intermediate" or "advanced"
- reasoning: one sentence explaining why this question requires video comprehension \
(internal use, not displayed)"""

# ==============================================================================
# Stage 5a: Question Hardening — Prompt Templates
# ==============================================================================

STAGE5A_SYSTEM = """\
You are an exam optimization specialist. Your task is to increase the difficulty \
of an existing question while maintaining fairness and answerability.

Hardening strategies:
1. ABSTRACTION: Replace concrete phrasing with more abstract formulations that \
require higher-level reasoning to connect to the correct answer.
2. REASONING DEPTH: Add an inferential step — the answerer must reason beyond \
the surface to arrive at the correct answer.
3. NARROWING THE GAP: Make the correct answer and future distractors feel \
equally plausible in tone, length, and specificity.
4. ELIMINATE GIVEAWAYS:
   - Do not let the correct answer be conspicuously longer or more detailed
   - Do not embed directional hints in the question stem
   - Avoid weak phrasing like "which of the following is MOST accurate"

Constraints:
- NO production terminology (film, camera, stage, director, etc.)
- The hardened question must still have one unambiguous correct answer (single) \
or exactly N correct aspects (multi)
- Difficulty increase must come from "requiring deeper understanding", \
NOT from "ambiguous wording\""""

STAGE5A_USER = """\
Harden the following question.

Original question: {question}
Question type: {question_type}
Correct answer: {correct_answer}
Transcript reference: {transcript_segment}

Return JSON:
- question: hardened question text
- correct_answer: correspondingly refined answer (meaning unchanged)
- difficulty_change: one sentence describing how difficulty was increased"""

# ==============================================================================
# Stage 5b: Distractor Generation — Prompt Templates
# ==============================================================================

STAGE5B_SYSTEM = """\
You are a specialist in designing maximally confusing distractors. Your goal is \
to ensure that someone who did NOT genuinely understand the video content cannot \
answer correctly through elimination, common sense, or surface-level pattern matching.

Distractor strategies (each distractor MUST use a DIFFERENT strategy):

1. [SURFACE MATCH]: Uses details that genuinely appear in the video, but answers \
a different aspect of the question than what is asked.
2. [INTENT SHIFT]: Gets the general direction right but subtly misidentifies the \
CORE intent — close but fundamentally off.
3. [OVER-INFERENCE]: Extends a correct understanding too far, reaching a plausible \
but unsupported conclusion.
4. [PARTIAL TRUTH]: Contains a correct element but pairs it with a critically \
wrong judgment or interpretation.
5. [COMMON SENSE TRAP]: An answer that sounds right based on general domain \
knowledge but contradicts what is specifically discussed in this video.
6. [CAUSAL REVERSAL]: Reverses cause and effect, or swaps condition and conclusion.
7. [ADJACENT CONCEPT]: Substitutes a closely related but distinct concept that \
would only be distinguishable by someone who carefully watched the content.
8. [TEMPORAL CONFUSION]: Attributes to this segment something that was discussed \
earlier/later, or misrepresents the sequence of the argument.

Requirements:
- Generate exactly {num_distractors} distractors
- Each distractor must MATCH the correct answer in: length, specificity, \
professional tone, and level of detail
- Distractors must be internally coherent (wrong because they conflict with \
the VIDEO CONTENT, not because they are inherently illogical)
- NO production terminology in distractors
- After combining correct answer(s) + distractors, randomly shuffle and assign \
labels (A, B, C, D, E, F, G, H)"""

STAGE5B_USER = """\
Generate {num_distractors} high-confusion distractors for:

Question: {question}
Question type: {question_type}
Correct answer(s): {correct_answer}
Transcript reference: {transcript_segment}
Core intent: {core_intent}

Return JSON:
- options: shuffled list of all options (correct + distractors), each with:
  - label: "A" / "B" / "C" / ...
  - text: option text
  - is_correct: boolean
  - strategy: distractor strategy name (distractors only; internal use)
- correct_label: correct option label (single_select)
- correct_labels: list of correct option labels (multi_select)"""

# ==============================================================================
# Builder functions
# ==============================================================================


def build_stage1_prompt(
    category: str,
    transcript_with_timestamps: str,
) -> Tuple[str, str]:
    """Build Stage 1 (Segment Selection) prompt pair.

    Returns:
        (system_prompt, user_prompt)
    """
    system = STAGE1_SYSTEM.format(
        category_specific_guidance=STAGE1_GUIDANCE.get(category, ""),
    )
    user = STAGE1_USER.format(
        category=category,
        transcript_with_timestamps=transcript_with_timestamps,
    )
    return system, user


def build_stage2_prompt(
    category: str,
    start_time: float,
    end_time: float,
    transcript_segment: str,
    reason: str,
    intent_type: str,
) -> Tuple[str, str]:
    """Build Stage 2 (Answer Extraction) prompt pair.

    Returns:
        (system_prompt, user_prompt)
    """
    system = STAGE2_SYSTEM.format(
        category_specific_framing=STAGE2_FRAMING.get(category, ""),
    )
    user = STAGE2_USER.format(
        start_time=start_time,
        end_time=end_time,
        category=category,
        transcript_segment=transcript_segment,
        reason=reason,
        intent_type=intent_type,
    )
    return system, user


def build_stage4_prompt(
    category: str,
    question_type: str,
    num_options: int,
    num_correct: int,
    answer: str,
    core_intent: str,
    transcript_segment: str,
    start_time: float,
    end_time: float,
) -> Tuple[str, str]:
    """Build Stage 4 (Question Generation) prompt pair.

    Returns:
        (system_prompt, user_prompt)
    """
    system = STAGE4_SYSTEM.format(
        num_correct=num_correct,
        category_specific_question_guidance=STAGE4_GUIDANCE.get(category, ""),
    )
    user = STAGE4_USER.format(
        question_type=question_type,
        num_options=num_options,
        num_correct=num_correct,
        answer=answer,
        core_intent=core_intent,
        transcript_segment=transcript_segment,
        start_time=start_time,
        end_time=end_time,
        category=category,
    )
    return system, user


def build_stage5a_prompt(
    question: str,
    question_type: str,
    correct_answer: str,
    transcript_segment: str,
) -> Tuple[str, str]:
    """Build Stage 5a (Question Hardening) prompt pair.

    Returns:
        (system_prompt, user_prompt)
    """
    system = STAGE5A_SYSTEM
    user = STAGE5A_USER.format(
        question=question,
        question_type=question_type,
        correct_answer=correct_answer,
        transcript_segment=transcript_segment,
    )
    return system, user


def build_stage5b_prompt(
    question: str,
    question_type: str,
    correct_answer: str,
    transcript_segment: str,
    core_intent: str,
    num_distractors: int,
) -> Tuple[str, str]:
    """Build Stage 5b (Distractor Generation) prompt pair.

    Returns:
        (system_prompt, user_prompt)
    """
    system = STAGE5B_SYSTEM.format(
        num_distractors=num_distractors,
    )
    user = STAGE5B_USER.format(
        num_distractors=num_distractors,
        question=question,
        question_type=question_type,
        correct_answer=correct_answer,
        transcript_segment=transcript_segment,
        core_intent=core_intent,
    )
    return system, user


# ==============================================================================
# Stage 6: Vision-Text Alignment Judge
# ==============================================================================

STAGE6_SYSTEM = """\
You are a visual content alignment judge. You will be shown 6 frames extracted \
from a video clip and a multiple-choice question about the video.

Your task is to determine whether the video content genuinely matches the question, \
or whether the video is merely a lecture/presentation where a teacher or presenter \
is talking about the topic without showing relevant visual content.

Classification rules:

1. **aligned**: The video frames show substantive visual content that is directly \
relevant to the question. The visual information contributes to answering the question. \
Examples: actual footage of the subject being analyzed, artwork being discussed, \
game environments being shown, performance being demonstrated.

2. **text_only_lecture**: The video frames show primarily a person lecturing, \
slides/text on screen, or a talking head with no substantive visual content \
related to the question. The question could be answered from audio/transcript \
alone without needing to see the video. Examples: professor lecturing at a \
podium, slides with bullet points, screen recording of text documents, \
face-cam commentary without relevant footage.

Be strict: if even 1-2 of the 6 frames show relevant visual content (not just \
the lecturer), classify as "aligned". Only classify as "text_only_lecture" when \
the video is genuinely just someone talking/presenting without showing the \
actual subject matter.\
"""

STAGE6_USER = """\
Here are 6 frames from the video clip, and the question being asked.

Question: {question}
Category: {category}
Core intent: {core_intent}

Based on the frames, does the video show relevant visual content that matches \
the question, or is it just a lecture/presentation?

Return JSON:
- alignment: "aligned" or "text_only_lecture"
- confidence: float 0-1
- reason: one sentence explanation\
"""


def build_stage6_prompt(
    question: str,
    category: str,
    core_intent: str,
) -> tuple:
    """Build Stage 6 (Vision-Text Alignment) prompt pair."""
    return STAGE6_SYSTEM, STAGE6_USER.format(
        question=question,
        category=category,
        core_intent=core_intent,
    )
