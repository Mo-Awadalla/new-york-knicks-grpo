"""Fixed, difficulty-agnostic prompt templates for Qwen2.5-0.5B-Instruct.

Every template takes ONLY `expression` (never `id` or `difficulty`), per Rule 6.
Demonstrations are fixed before inference, from the competition examples or
supplied training rows. No split files are read when building a prompt.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

DEFAULT_PROMPT = "chat_3shot_split"

SYSTEM_PLAIN = (
    "You are a precise arithmetic solver. Show brief step-by-step work and end "
    "with a separate final line in the exact format: FINAL: <integer>"
)

SYSTEM_COT = (
    "Solve the integer arithmetic expression step by step, breaking multi-digit "
    "multiplications into tens and ones. End with a separate final line: FINAL: <integer>"
)

# Each entry maps prompt_name -> (system_prompt, list of (user_expr, assistant_cot) fixed turns)
_FIXED_CHAT_TEMPLATES: Dict[str, Tuple[str, List[Tuple[str, str]]]] = {
    "plain": (SYSTEM_PLAIN, []),
    "chat_3shot_split": (
        SYSTEM_COT,
        [
            ("36 + 7 * 8", "7 * 8 = 56\n36 + 56 = 92\nFINAL: 92"),
            (
                "(43 - 17) * 6",
                "43 - 17 = 26\n20 * 6 = 120\n6 * 6 = 36\n120 + 36 = 156\nFINAL: 156",
            ),
            (
                "34 * 73 - 22",
                "34 * 70 = 2380\n34 * 3 = 102\n2380 + 102 = 2482\n2482 - 22 = 2460\nFINAL: 2460",
            ),
        ],
    ),
    "chat_4shot_clean": (
        SYSTEM_COT,
        [
            ("47 + 38", "47 + 38 = 85\nFINAL: 85"),
            ("36 + 7 * 8", "7 * 8 = 56\n36 + 56 = 92\nFINAL: 92"),
            (
                "(43 - 17) * 6",
                "43 - 17 = 26\n20 * 6 = 120\n6 * 6 = 36\n120 + 36 = 156\nFINAL: 156",
            ),
            (
                "34 * 73 - 22",
                "73 = 70 + 3\n34 * 70 = 2380\n34 * 3 = 102\n2380 + 102 = 2482\n2482 - 22 = 2460\nFINAL: 2460",
            ),
        ],
    ),
    "chat_3shot_4prod": (
        SYSTEM_COT,
        [
            ("36 + 7 * 8", "7 * 8 = 56\n36 + 56 = 92\nFINAL: 92"),
            (
                "(43 - 17) * 6",
                "43 - 17 = 26\n20 * 6 = 120\n6 * 6 = 36\n120 + 36 = 156\nFINAL: 156",
            ),
            (
                "34 * 73 - 22",
                "30 * 70 = 2100\n30 * 3 = 90\n4 * 70 = 280\n4 * 3 = 12\n"
                "2100 + 90 = 2190\n2190 + 280 = 2470\n2470 + 12 = 2482\n"
                "2482 - 22 = 2460\nFINAL: 2460",
            ),
        ],
    ),
    "chat_4shot_4prod": (
        SYSTEM_COT,
        [
            ("47 + 38", "47 + 30 = 77\n77 + 8 = 85\nFINAL: 85"),
            ("36 + 7 * 8", "7 * 8 = 56\n36 + 56 = 92\nFINAL: 92"),
            (
                "(43 - 17) * 6",
                "43 - 17 = 26\n20 * 6 = 120\n6 * 6 = 36\n120 + 36 = 156\nFINAL: 156",
            ),
            (
                "34 * 73 - 22",
                "30 * 70 = 2100\n30 * 3 = 90\n4 * 70 = 280\n4 * 3 = 12\n"
                "2100 + 90 = 2190\n2190 + 280 = 2470\n2470 + 12 = 2482\n"
                "2482 - 22 = 2460\nFINAL: 2460",
            ),
        ],
    ),
    "chat_4shot_grouped": (
        SYSTEM_COT,
        [
            ("47 + 38", "47 + 30 = 77\n77 + 8 = 85\nFINAL: 85"),
            ("36 + 7 * 8", "7 * 8 = 56\n36 + 56 = 92\nFINAL: 92"),
            (
                "(43 - 17) * 6",
                "43 - 17 = 26\n20 * 6 = 120\n6 * 6 = 36\n120 + 36 = 156\nFINAL: 156",
            ),
            (
                "34 * 73 - 22",
                "30 * 70 = 2100\n4 * 70 = 280\n2100 + 280 = 2380\n"
                "30 * 3 = 90\n4 * 3 = 12\n90 + 12 = 102\n"
                "2380 + 102 = 2482\n2482 - 22 = 2460\nFINAL: 2460",
            ),
        ],
    ),
}

# Fixed demonstration ablation. Each suffix names a train.csv demonstration,
# not a prediction row. Traces are the modal correct round-4 training rollouts.
_SPLIT = _FIXED_CHAT_TEMPLATES[DEFAULT_PROMPT][1]
_CLEAN = _FIXED_CHAT_TEMPLATES["chat_4shot_clean"][1]
_SHOTS = {
    "0328": ("42 * 73 - 50", "42 * 70 = 2940\n42 * 3 = 126\n2940 + 126 = 3066\n3066 - 50 = 3016\nFINAL: 3016"),
    "0521": ("71 * 99 - 36", "71 * 90 = 6390\n71 * 9 = 639\n6390 + 639 = 7029\n7029 - 36 = 6993\nFINAL: 6993"),
    "0841": ("49 * 78 - 67", "49 * 70 = 3430\n49 * 8 = 392\n3430 + 392 = 3822\n3822 - 67 = 3755\nFINAL: 3755"),
    "1248": ("51 * 69 - 78", "51 * 60 = 3060\n51 * 9 = 459\n3060 + 459 = 3519\n3519 - 78 = 3441\nFINAL: 3441"),
}
for _key, _turn in _SHOTS.items():
    _FIXED_CHAT_TEMPLATES[f"append_{_key}"] = (SYSTEM_COT, [*_SPLIT, _turn])
for _key in ("0521", "0841"):
    _FIXED_CHAT_TEMPLATES[f"swap_{_key}"] = (SYSTEM_COT, [*_SPLIT[:-1], _SHOTS[_key]])
    _FIXED_CHAT_TEMPLATES[f"clean_{_key}"] = (SYSTEM_COT, [*_CLEAN, _SHOTS[_key]])
for _first, _last in (("0328", "0521"), ("0521", "0841")):
    _FIXED_CHAT_TEMPLATES[f"pair_{_first}_{_last}"] = (
        SYSTEM_COT, [*_SPLIT[:-1], _SHOTS[_first], _SHOTS[_last]]
    )

PROMPT_TEMPLATES: Dict[str, str] = {k: v[0] for k, v in _FIXED_CHAT_TEMPLATES.items()}


def build_messages(expression: str, prompt_name: str = DEFAULT_PROMPT) -> List[Dict[str, str]]:
    """Build fixed Qwen2.5 chat messages conditioned ONLY on `expression`."""
    if prompt_name not in _FIXED_CHAT_TEMPLATES:
        raise ValueError(f"Unknown prompt_name={prompt_name!r}; choose from {list(_FIXED_CHAT_TEMPLATES)}")
    sys_msg, shots = _FIXED_CHAT_TEMPLATES[prompt_name]
    messages: List[Dict[str, str]] = [{"role": "system", "content": sys_msg}]
    for ex_expr, ex_cot in shots:
        messages.append({"role": "user", "content": f"Expression: {ex_expr}"})
        messages.append({"role": "assistant", "content": ex_cot})
    messages.append({"role": "user", "content": f"Expression: {expression}"})
    return messages
