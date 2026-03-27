"""Training configuration for PhysicsLLM LoRA fine-tuning."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainingConfig:
    """Configuration for LoRA fine-tuning of a physics reasoning model.

    NOTE: This dataclass defines hyperparameters only. It does not run training.
    Actual training requires PyTorch + PEFT and runs separately on nc-rig RTX 5080.
    """

    base_model: str
    lora_r: int
    lora_alpha: float
    target_modules: list[str]
    epochs: int
    lr: float
    batch_size: int
    output_dir: str

    @staticmethod
    def default_config() -> "TrainingConfig":
        """Return a sensible default LoRA configuration for Qwen2.5-7B.

        Returns:
            TrainingConfig with recommended hyperparameters for physics QA.
        """
        return TrainingConfig(
            base_model="Qwen/Qwen2.5-7B-Instruct",
            lora_r=16,
            lora_alpha=32.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            epochs=3,
            lr=2e-4,
            batch_size=4,
            output_dir="./checkpoints/physicsllm-lora",
        )
