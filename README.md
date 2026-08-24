# SERGE

Official implementation of:

**From Homogeneity to Diversity: Self-Refined GRPO for Short-form Video Copywriting Generation**

SERGE is a framework for short-form video spoken copywriting generation, consisting of two key components:

1. **Fine-Grained Reward Modeling** — reward model trained via a multi-stage pipeline (diverse candidate generation, multi-dimensional evaluation, margin-based pair construction).
2. **Diversity-Guided Self-Refined GRPO** — online policy optimization that mitigates diversity degradation while improving generation quality.

---

## Repository Structure

```
SERGE/
├── Code-SERGE/          # Source code
│   ├── AttitudeAgent/   # Data processing & evaluation utilities
│   ├── LLaMA-Factory/   # Reward model training (LLaMA-Factory framework)
│   ├── verl-0.6.1/      # Self-refined GRPO training (verl library)
│   └── README.md        # 👉 Full setup & usage instructions
└── Dataset-SERGE/       # Datasets
    ├── RM-train-test/   # Reward model training/testing data
    └── RL-train-test/   # GRPO training/testing data
```

> 📖 **For environment setup, training commands, and inference, see [`Code-SERGE/README.md`](Code-SERGE/README.md).**

---

## Quick Start

Each module uses an **independent conda environment**:

| Module | Env name | Directory |
| --- | --- | --- |
| Data Processing | `ayy3.11` | `Code-SERGE/AttitudeAgent/` |
| Reward Model Training | `llama_factory` | `Code-SERGE/LLaMA-Factory/` |
| GRPO Training | `grpo` | `Code-SERGE/verl-0.6.1/` |

See [`Code-SERGE/README.md`](Code-SERGE/README.md) for the complete pipeline (pair construction → reward model training → self-refined GRPO → inference).

## Third-Party Frameworks

`LLaMA-Factory/` and `verl-0.6.1/` are vendored copies of the upstream projects ([hiyouga/LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory), [volcengine/verl](https://github.com/volcengine/verl)) for reproducibility. Please refer to their respective licenses.
