# PhysicsLLM

LoRA fine-tune scaffold for equation-grounded physical reasoning — training pipeline + constraint validator.

## Overview

PhysicsLLM provides infrastructure for fine-tuning language models on physics reasoning tasks.
Training requires an RTX 5080 GPU (runs separately on nc-rig). This repo contains:

- **ConstraintValidator**: Extracts equations from text and validates physical constraints
- **DataFormatter**: Formats training pairs as JSONL
- **TrainingConfig**: LoRA configuration dataclass
- **PhysicsDataset**: 50 hardcoded examples across kinematics, thermodynamics, electromagnetism, quantum

## Install

```bash
pip install -e ".[dev]"
```

## Note

Training infrastructure requires PyTorch + PEFT (LoRA). The scaffold is ready for contributors
to wire in the training loop. See `TrainingConfig.default_config()` for hyperparameters.

## License

MIT
