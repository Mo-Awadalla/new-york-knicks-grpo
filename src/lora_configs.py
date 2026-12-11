"""LoRA configurations for Qwen2.5-0.5B-Instruct under the <= 1,000,000 trainable parameter cap."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

MAX_TRAINABLE_PARAMS = 1_000_000
BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


@dataclass(frozen=True)
class LoraPreset:
    name: str
    target_modules: List[str]
    r: int
    lora_alpha: int
    lora_dropout: float = 0.0
    use_rslora: bool = False
    rank_pattern: Optional[Dict[str, int]] = None
    alpha_pattern: Optional[Dict[str, int]] = None
    expected_params: int = 0


LORA_PRESETS: Dict[str, LoraPreset] = {
    # Exact supplied starter configuration from competition Description
    "starter_qv_r8": LoraPreset(
        name="starter_qv_r8",
        target_modules=["q_proj", "v_proj"],
        r=8,
        lora_alpha=16,
        expected_params=540_672,
    ),
    # Primary candidate: all 7 linear layers, MLP-heavy (attn r=1, MLP r=2)
    "all7_attn1_mlp2": LoraPreset(
        name="all7_attn1_mlp2",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        r=1,
        lora_alpha=2,
        rank_pattern={"gate_proj": 2, "up_proj": 2, "down_proj": 2},
        alpha_pattern={"gate_proj": 4, "up_proj": 4, "down_proj": 4},
        expected_params=964_608,
    ),
    # Candidate B: all 7 linear layers, attn-heavy (attn r=4, MLP r=1)
    "all7_attn4_mlp1": LoraPreset(
        name="all7_attn4_mlp1",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        r=1,
        lora_alpha=2,
        rank_pattern={"q_proj": 4, "k_proj": 4, "v_proj": 4, "o_proj": 4},
        alpha_pattern={"q_proj": 8, "k_proj": 8, "v_proj": 8, "o_proj": 8},
        expected_params=955_392,
    ),
    # Candidate C: attention-only q/k/v/o r=7
    "qkvo_r7": LoraPreset(
        name="qkvo_r7",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        r=7,
        lora_alpha=14,
        expected_params=946_176,
    ),
    # Candidate D: all 7 uniform r=1 (compact ~550k budget matching starter param count!)
    "all7_r1": LoraPreset(
        name="all7_r1",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        r=1,
        lora_alpha=2,
        expected_params=549_888,
    ),
}


def patch_peft_torchao_guard() -> None:
    """Avoid PEFT 0.21 crash when Kaggle pre-installs incompatible torchao 0.10."""
    try:
        import peft.import_utils as _piu
        import peft.tuners.lora.torchao as _ptao

        _piu.is_torchao_available = lambda: False
        _ptao.is_torchao_available = lambda: False
    except Exception:
        pass


def build_peft_config(preset_name: str):
    """Instantiate peft.LoraConfig for a preset name."""
    patch_peft_torchao_guard()
    from peft import LoraConfig

    if preset_name not in LORA_PRESETS:
        raise ValueError(f"Unknown preset {preset_name!r}; choose from {list(LORA_PRESETS)}")
    p = LORA_PRESETS[preset_name]
    kwargs = dict(
        r=p.r,
        lora_alpha=p.lora_alpha,
        target_modules=list(p.target_modules),
        lora_dropout=p.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        use_rslora=p.use_rslora,
    )
    if p.rank_pattern:
        kwargs["rank_pattern"] = dict(p.rank_pattern)
    if p.alpha_pattern:
        kwargs["alpha_pattern"] = dict(p.alpha_pattern)
    return LoraConfig(**kwargs)


def count_trainable_params(model) -> tuple[int, int]:
    """Return (trainable_params, total_params) and assert <= MAX_TRAINABLE_PARAMS."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    assert trainable <= MAX_TRAINABLE_PARAMS, (
        f"Trainable parameter budget exceeded: {trainable:,} > {MAX_TRAINABLE_PARAMS:,}"
    )
    return trainable, total
