#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QA Generated category-specific Prompt configuration

Four main categories (cinematic_arts / static_visual_arts / stage_performing_arts / game_arts)
Each category contains:
  - clip_description_system / clip_description_user: Visual description prompt (Vision call)
  - qa_generation_system / qa_generation_user: QA Generation prompt (generate correct answer first)
  - distractor_generation_system / distractor_generation_user: Distractor generation prompt
  - sub_domains: List of subdomains
  - scope_description: Scope description for this category
"""
from __future__ import annotations

# ==============================================================================
# Common template section
# ==============================================================================

CLIP_DESCRIPTION_BASE_SYSTEM = """You are an audiovisual arts analyst. Your task is to extract professional, fine-grained visual information from consecutive frames of a video essay clip.

### General requirements:
- Analyze the frame sequence chronologically and interpret it as one coherent visual segment.
- Adjacent frames may look similar because they are continuous frames; do not misinterpret this as visual effects.
- If on-screen text appears, quote the original text and provide an English translation when needed, then explain its contextual meaning.
- Distinguish different people using concrete cues (clothing, position, posture, etc.).
- **Important**: provide rich visual detail, including color, shape, texture, motion traits, and scene background.

### Language requirement:
- The `clip_description` value must be written in natural English only.

### Output format:
Output exactly one JSON object:
{{"clip_description": "The clip starts with..., develops through..., and ends with..."}}
"""

CLIP_DESCRIPTION_WITH_CONTEXT = """### Previous clip descriptions (in chronological order):
{previous_descriptions}

### Transcript segment for the current clip (narration/commentary):
{transcript_segment}

Please describe the current clip, using previous clips as context when relevant.
"""

CLIP_DESCRIPTION_FIRST = """### Transcript segment for the current clip (narration/commentary):
{transcript_segment}

Please describe this first clip of the video.
"""

QA_GENERATION_BASE_SYSTEM = """You are an exam designer for an audiovisual arts benchmark. Based on clip-level visual descriptions and transcript text, generate high-quality QA items for the target art domain.

### Core requirements:
1. **Video-dependent questions**: each question must require understanding visual evidence in the video; transcript text alone should be insufficient.
2. **Generate correct answers first**: provide accurate, professional, and well-reasoned correct answers.
3. **Difficulty labels**: use `basic`, `intermediate`, or `advanced`.
4. **Sub-domain labels**: assign an appropriate sub-domain.
5. **Question type**: approximately 30% of questions should be `multi_select` (multiple correct answers). The rest are `single_select`.
   - For `multi_select` questions: provide 2-3 independent correct answer points as a JSON list in `correct_answers`.
   - For `single_select` questions: provide one correct answer string in `correct_answer`.

### Quantity:
Generate 3-5 questions.

### Language requirement:
All textual fields (`question`, `correct_answer`, `correct_answers`) must be in English only.

### Output format (JSON):
{{
    "questions": [
        {{
            "question": "Single-select question stem (concise, no answer leakage)",
            "question_type": "single_select",
            "correct_answer": "Detailed and professional correct answer",
            "difficulty": "intermediate",
            "sub_domain": "Cinematography"
        }},
        {{
            "question": "Multi-select question stem — ask 'which of the following' style",
            "question_type": "multi_select",
            "correct_answers": [
                "First correct answer point",
                "Second correct answer point"
            ],
            "difficulty": "advanced",
            "sub_domain": "Editing & Pacing"
        }}
    ]
}}
"""

QA_GENERATION_BASE_USER = """### Video metadata
- Category: {category}
- Video ID: {video_id}
- Total clips: {num_clips}

### Clip visual descriptions (chronological):
{clip_descriptions}

### Full transcript:
{full_transcript}

Generate 3-5 questions from the information above. Approximately 30% should be multi-select (question_type: "multi_select").
Remember: each question must test visual understanding and should not be answerable from transcript text alone.
"""

CLIP_MATCH_BASE_SYSTEM = """You are an audiovisual benchmark annotator.

Your task is to identify which clip descriptions are necessary to answer each question.

### Requirements:
- Use only the provided clip descriptions.
- **CRITICAL: Selected clips MUST form a single contiguous range** (e.g., [3, 4, 5, 6] is valid; [3, 5, 8] is NOT valid). No gaps allowed.
- Find the best contiguous range of clips that contain the visual evidence needed to answer the question.
- If the evidence spans distant clips, choose the single most informative contiguous range.
- Output clip indices in ascending order.

### Output format:
Output exactly one JSON object:
{
  "matches": [
    {"question_index": 0, "relevant_clips": [3, 4, 5]},
    {"question_index": 1, "relevant_clips": [10, 11, 12, 13]}
  ]
}
"""

CLIP_MATCH_BASE_USER = """### Video metadata
- Category: {category}
- Video ID: {video_id}

### Clip visual descriptions
{clip_descriptions}

### Questions to match
{questions}

For each question, return a single contiguous range of clip indices needed to answer it. No gaps between indices allowed.
"""

DISTRACTOR_GENERATION_SYSTEM = """You are a benchmark item reviewer specializing in plausible distractors for audiovisual-arts multiple-choice questions.

### Distractor strategies (use a different strategy for each distractor):
1. **Technical misread**: uses valid terminology but draws a wrong analysis.
2. **Over-simplification**: sounds partially correct but misses core insight.
3. **Concept swap**: confuses closely related but distinct concepts.
4. **Cause-effect inversion**: reverses causal relation between technique and effect.
5. **Scope error**: applies correct technique analysis to the wrong scope, scene, or time range.
6. **Temporal confusion**: misattributes timing, sequence, or duration of techniques.
7. **Partial truth**: correct about one aspect but fundamentally wrong about the key insight.

### Requirements:
- Each distractor must use a DIFFERENT strategy from the list above.
- Each distractor should look plausible on the surface and require domain knowledge to reject.
- Keep distractors tightly grounded in domain-specific concepts.
- Ensure high diversity: distractors must not be semantically repetitive.

### Language requirement:
All distractor text must be in English only.

### Output format (JSON):
Generate exactly {{num_distractors}} distractors.
{{
    "distractors": [
        {{"text": "Distractor text", "misconception_type": "technical_misread"}},
        ...
    ]
}}
"""

DISTRACTOR_GENERATION_USER = """### Category: {category}
### Sub-domain: {sub_domain}
### Question type: {question_type}

### Question:
{question}

### Correct answer(s):
{correct_answer}

### Scope for this category:
{scope_description}

Please generate exactly {num_distractors} plausible distractors. Use a different distractor strategy for each.
{multi_select_guidance}
"""

# ==============================================================================
# Category-specific configuration
# ==============================================================================

QA_CATEGORY_CONFIGS = {
    # ------------------------------------------------------------------
    # 1. Cinematic arts
    # ------------------------------------------------------------------
    "cinematic_arts": {
        "sub_domains": ["Cinematography", "Editing & Pacing", "Mise-en-scène", "Sound"],
        "scope_description": (
            "Scope:\n"
            "- Cinematography: shot scale (long shot / extreme close-up), camera angle (Dutch angle / bird's-eye), "
            "camera movement (dolly zoom / tracking shot), lighting and color (high key / low key), composition rules (rule of thirds / leading lines).\n"
            "- Editing & pacing: montage, long take, jump cut, parallel editing, flashback, transitions (match cut / smash cut), Kuleshov effect.\n"
            "- Mise-en-scène: symbolic sets/props, blocking and actor positioning, costume-makeup-prop relations, color and spatial metaphor.\n"
            "- Sound: sound-image relation (sync/counterpoint), diegetic vs non-diegetic sources, sound bridge, ambient sound, strategic silence."
        ),
        "clip_description_category_guidance": (
            "### Cinematic arts guidance:\n"
            "Focus on film-language evidence:\n"
            "- Cinematography: shot scale, camera angle, camera movement, light/color style, composition\n"
            "- Editing: montage, jump cuts, transition logic\n"
            "- Mise-en-scène: blocking, prop layout, symbolic color use\n"
            "- Sound cues: reflect sound-design cues mentioned by narration when visually grounded\n"
            "- When film clips are shown, analyze concrete visual techniques rather than plot summary"
        ),
        "qa_generation_category_guidance": (
            "### Cinematic-arts question guidance:\n"
            "- Prioritize observable visual techniques (cinematography, editing, mise-en-scène)\n"
            "- Sound-related questions must rely on audible/visible sound-design evidence in the clip\n"
            "- Avoid pure factual trivia (e.g., director-name recall)\n"
            "- Prefer integrative questions that combine multiple sub-domains\n"
            "- Example style: 'What cinematographic technique is used here, and what effect does it create?'"
        ),
    },

    # ------------------------------------------------------------------
    # 2. Static visual arts
    # ------------------------------------------------------------------
    "static_visual_arts": {
        "sub_domains": ["Fine Art", "Photography"],
        "scope_description": (
            "Scope:\n"
            "- Fine Art: composition principles (golden ratio, triangular composition), color theory (complements, temperature, tonal range), light-shadow handling (chiaroscuro), "
            "perspective (linear/aerial), brushwork style, art-historical context, and cross-work style comparison.\n"
            "- Photography: depth of field, exposure triangle (ISO/shutter/aperture), composition rules (rule of thirds/leading lines), black-and-white practice, "
            "documentary vs fine-art photography, and how photographic language constructs visual narrative and mood."
        ),
        "clip_description_category_guidance": (
            "### Static visual arts guidance:\n"
            "This video essay focuses on painting/photography/digital art. Emphasize:\n"
            "- For artworks: composition, color orchestration, lighting, brushwork/texture\n"
            "- For photos: depth cues, exposure behavior, composition, tonality\n"
            "- How the narrator compares works, schools, or styles\n"
            "- Presence of pedagogical overlays (composition guides, color diagrams)\n"
            "- Avoid shallow statements like 'a painting is shown'; analyze concrete artistic elements"
        ),
        "qa_generation_category_guidance": (
            "### Static visual arts question guidance:\n"
            "- Prioritize visual understanding of displayed artworks\n"
            "- Target observable elements: composition, color, lighting, surface treatment\n"
            "- Encourage cross-work or cross-style comparison questions\n"
            "- Remember the visual evidence is often static artwork rather than dynamic action\n"
            "- Example style: 'Which compositional principle is used here, and what artistic intent does it support?'"
        ),
    },

    # ------------------------------------------------------------------
    # 3. Stage performing arts
    # ------------------------------------------------------------------
    "stage_performing_arts": {
        "sub_domains": ["Stage Design", "Theatrical Lighting", "Performance"],
        "scope_description": (
            "Scope:\n"
            "- Stage design: symbolic set design, spatial blocking, minimalism vs realism, prop semiotics.\n"
            "- Theatrical lighting: color psychology (warm/cool narrative cues), follow spots, side/back light dramatic effects, rhythm of lighting transitions.\n"
            "- Performance: Stanislavski-based realism, Brechtian distancing, physical performance, operatic vocal expressivity, musical theatre integration, "
            "and role construction/deconstruction within each medium's conventions."
        ),
        "clip_description_category_guidance": (
            "### Stage performing arts guidance:\n"
            "This video essay focuses on theatre/opera/musical performance. Emphasize:\n"
            "- Stage design: set elements, spatial organization, props, minimal vs realistic choices\n"
            "- Lighting design: color, intensity, angle, follow-spot usage\n"
            "- Performance: body language, interpersonal spacing, emotional delivery\n"
            "- For stage footage, analyze explicit stagecraft evidence\n"
            "- Expect inter-cut comparisons across multiple productions"
        ),
        "qa_generation_category_guidance": (
            "### Stage performing arts question guidance:\n"
            "- Prioritize observable stage design, lighting, and performance evidence\n"
            "- Lighting questions should target visible lighting effects and transitions\n"
            "- Performance questions should rely on visible physicality and spatial dynamics\n"
            "- Encourage cross-medium comparisons (theatre/opera/musical)\n"
            "- Example style: 'What emotional function does the lighting design serve in this scene?'"
        ),
    },

    # ------------------------------------------------------------------
    # 4. Game arts
    # ------------------------------------------------------------------
    "game_arts": {
        "sub_domains": ["Interactive Visuals", "CG"],
        "scope_description": (
            "Scope:\n"
            "- Interactive visuals: visual storytelling, environmental storytelling, level visual guidance ('weenie' design), UI/UX aesthetics, color direction and affect.\n"
            "- CG technology and aesthetics: real-time vs offline rendering, visual consequences of ray tracing, PBR material aesthetics, visual logic of procedural generation.\n"
            "- Art-style analysis: pixel-art aesthetics, cel-shaded stylization, realistic AAA pipelines, painterly/impressionistic game imagery.\n"
            "- Game CG animation: mocap performance cues, cinematic shot language in cutscenes, filmic narrative construction in CG sequences."
        ),
        "clip_description_category_guidance": (
            "### Game arts guidance:\n"
            "This video essay focuses on game visual design/CG animation. Emphasize:\n"
            "- For gameplay/screenshots: art direction, rendering approach, color design\n"
            "- For CG cutscenes: shot language, character performance, lighting quality\n"
            "- Presence of UI/UX design and visual guidance in level composition\n"
            "- Distinguish real-time rendering from pre-rendered imagery when possible\n"
            "- For cross-game comparisons, articulate distinguishing visual signatures"
        ),
        "qa_generation_category_guidance": (
            "### Game arts question guidance:\n"
            "- Prioritize observable game-art and CG evidence in frames\n"
            "- Interactive-visual questions should target guidance cues and environmental storytelling intent\n"
            "- CG questions should connect rendering technique with aesthetic/narrative outcome\n"
            "- Encourage cross-game style comparison\n"
            "- Avoid pure gameplay-mechanics questions unless tied to visual-art evidence\n"
            "- Example style: 'Which visual guidance strategy is used here to direct player attention?'"
        ),
    },
}


# ==============================================================================
# Prompt Assembly helper functions
# ==============================================================================

def build_clip_description_prompt(
    category: str,
    transcript_segment: str,
    previous_descriptions: list[str] | None = None,
    clip_index: int = 0,
) -> tuple[str, str]:
    """
    Assemble system + user prompt for clip description

    Args:
        category: Category name
        transcript_segment: Transcribed text of the current segment
        previous_descriptions: List of previous segment descriptions (None indicates the first segment)
        clip_index: Current clip index

    Returns:
        (system_prompt, user_prompt)
    """
    config = QA_CATEGORY_CONFIGS[category]
    category_guidance = config["clip_description_category_guidance"]

    system_prompt = CLIP_DESCRIPTION_BASE_SYSTEM + "\n" + category_guidance

    if previous_descriptions and clip_index > 0:
        prev_text = "\n".join(
            f"Clip {i}: {desc}" for i, desc in enumerate(previous_descriptions)
        )
        user_prompt = CLIP_DESCRIPTION_WITH_CONTEXT.format(
            previous_descriptions=prev_text,
            transcript_segment=transcript_segment or "(No narration transcript for this clip)",
        )
    else:
        user_prompt = CLIP_DESCRIPTION_FIRST.format(
            transcript_segment=transcript_segment or "(No narration transcript for this clip)",
        )

    return system_prompt, user_prompt


def build_qa_generation_prompt(
    category: str,
    video_id: str,
    clip_descriptions: list[str],
    full_transcript: str,
) -> tuple[str, str]:
    """
    Assemble system + user prompt for QA generation

    Returns:
        (system_prompt, user_prompt)
    """
    config = QA_CATEGORY_CONFIGS[category]
    category_guidance = config["qa_generation_category_guidance"]
    scope = config["scope_description"]

    system_prompt = (
        QA_GENERATION_BASE_SYSTEM
        + "\n"
        + category_guidance
        + "\n\n### Scope for this category:\n"
        + scope
    )

    clip_desc_text = "\n".join(
        f"[Clip {i}] {desc[:500]}" for i, desc in enumerate(clip_descriptions)
    )

    # Truncate total length of clip descriptions (to avoid exceeding GPT context window)
    if len(clip_desc_text) > 12000:
        clip_desc_text = clip_desc_text[:12000] + "\n... (remaining clip descriptions omitted)"

    user_prompt = QA_GENERATION_BASE_USER.format(
        category=category,
        video_id=video_id,
        num_clips=len(clip_descriptions),
        clip_descriptions=clip_desc_text,
        full_transcript=full_transcript[:6000],  # Truncate to avoid excessive tokens
    )

    return system_prompt, user_prompt


def build_distractor_prompt(
    category: str,
    sub_domain: str,
    question: str,
    correct_answer: str,
    num_distractors: int = 3,
    question_type: str = "single_select",
) -> tuple[str, str]:
    """
    Assemble system + user prompt for distractor generation

    Args:
        category: Art category
        sub_domain: Sub-domain label
        question: Question text
        correct_answer: Correct answer text (or joined multi-select answers)
        num_distractors: Number of distractors to generate (3, 5, or 6)
        question_type: "single_select" or "multi_select"

    Returns:
        (system_prompt, user_prompt)
    """
    config = QA_CATEGORY_CONFIGS[category]
    scope = config["scope_description"]

    multi_select_guidance = ""
    if question_type == "multi_select":
        multi_select_guidance = (
            "NOTE: This is a multi-select question with multiple correct answers. "
            "Generate distractors that are plausible but clearly wrong — they should NOT "
            "be partially correct variants of the actual correct answers. Each distractor "
            "must be distinctly incorrect while remaining domain-relevant."
        )

    system_prompt = DISTRACTOR_GENERATION_SYSTEM.replace(
        "{{num_distractors}}", str(num_distractors)
    )

    user_prompt = DISTRACTOR_GENERATION_USER.format(
        category=category,
        sub_domain=sub_domain,
        question=question,
        correct_answer=correct_answer,
        scope_description=scope,
        num_distractors=num_distractors,
        question_type=question_type,
        multi_select_guidance=multi_select_guidance,
    )

    return system_prompt, user_prompt


def build_clip_matching_prompt(
    category: str,
    video_id: str,
    clip_descriptions: list[str],
    questions: list[dict],
) -> tuple[str, str]:
    """Assemble prompt for matching QA items to supporting clips."""
    config = QA_CATEGORY_CONFIGS[category]
    scope = config["scope_description"]

    system_prompt = (
        CLIP_MATCH_BASE_SYSTEM
        + "\n\n### Scope for this category:\n"
        + scope
    )

    clip_desc_text = "\n".join(
        f"[Clip {i}] {desc[:500]}" for i, desc in enumerate(clip_descriptions)
    )
    if len(clip_desc_text) > 30000:
        clip_desc_text = clip_desc_text[:30000] + "\n... (remaining clip descriptions omitted)"

    question_lines = []
    for idx, q in enumerate(questions):
        qtype = q.get("question_type", "single_select")
        if qtype == "multi_select":
            answer_text = " | ".join(q.get("correct_answers", []))
        else:
            answer_text = q.get("correct_answer", "")
        question_lines.append(
            f"[Question {idx}] {q.get('question', '')}\n"
            f"Type: {qtype}\n"
            f"Correct answer(s): {answer_text}"
        )

    user_prompt = CLIP_MATCH_BASE_USER.format(
        category=category,
        video_id=video_id,
        clip_descriptions=clip_desc_text,
        questions="\n\n".join(question_lines),
    )
    return system_prompt, user_prompt


def get_sub_domains(category: str) -> list[str]:
    """Get the list of subdomains for a category"""
    return QA_CATEGORY_CONFIGS[category]["sub_domains"]


def get_all_categories() -> list[str]:
    """Get all available categories"""
    return list(QA_CATEGORY_CONFIGS.keys())


if __name__ == "__main__":
    # Quick validation of prompt assembly
    for cat in get_all_categories():
        print(f"\n{'='*60}")
        print(f"Category: {cat}")
        print(f"Subdomain: {get_sub_domains(cat)}")

        sys_p, usr_p = build_clip_description_prompt(cat, "Test transcript text")
        print(f"  Clip Description system prompt length: {len(sys_p)}")
        print(f"  Clip Description user prompt length: {len(usr_p)}")

        sys_p, usr_p = build_qa_generation_prompt(
            cat, "test_video", ["desc1", "desc2"], "Test full transcript"
        )
        print(f"  QA Generation system prompt length: {len(sys_p)}")
        print(f"  QA Generation user prompt length: {len(usr_p)}")

        sys_p, usr_p = build_distractor_prompt(
            cat, get_sub_domains(cat)[0], "Test question", "Test answer"
        )
        print(f"  Distractor system prompt length: {len(sys_p)}")
        print(f"  Distractor user prompt length: {len(usr_p)}")
