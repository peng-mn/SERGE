# 1. Project Overview

This repository contains the official implementation of our paper:

**From Homogeneity to Diversity: Self-Refined GRPO for Short-form Video Copywriting Generation**.

We propose **SERGE**, a framework for short-form video spoken copywriting generation, consisting of two key components:
(1) **Fine-Grained Reward Modeling**; (2) **Diversity-Guided Self-Refined GRPO**.

First, the reward model is trained through a multi-stage pipeline including diverse candidate generation, multi-dimensional evaluation, and margin-based pair construction. The trained reward model provides reliable quality signals for RL. Second, during online policy optimization, SERGE employs a diversity-guided self-refined GRPO algorithm to mitigate diversity degradation that can occur when improving generation quality.

---

# 2. Repository Structure

```
.
├── AttitudeAgent/
│   ├── program_data
│   ├── scripts/
│   │   └── rl/
│   │       └── reward_model/
│   │           ├── multi_prompts.py
│   │           ├── prepare_training_data_multimodel.py
│   │           ├── test_rm_multimodel.py
│   │           ├── generate_insurance.py
│   │           └── diversity/
│   │               └── all_diversity_n_rollout_jieba.py
├── LLaMA-Factory/
├── verl-0.6.1/
└── README.md
```

**Module description**

- `AttitudeAgent`  
  This module provides data processing and evaluation utilities used across the pipeline. It includes copywriting for reward model training data construction, reward model scoring, deployment of the trained RL policy for inference, and diversity computation for generated copywriting outputs.

- `LLaMA-Factory`  
  Reward model training based on the **LLaMA-Factory** framework.

- `verl-0.6.1`  
  Self-refined GRPO training using the **verl** library.

---

# 3. Environment Setup

Each module uses an **independent environment**.  
Please follow the instructions below to set up the environments.

---

## Environment 1: Data Processing

```bash
cd AttitudeAgent

conda create -n ayy3.11 python=3.11
conda activate ayy3.11

pip install -r requirements.txt
```

---

## Environment 2: Reward Model Training (LLaMA-Factory)

```bash
cd LLaMA-Factory

conda create -n llama_factory python=3.11
conda activate llama_factory

pip install -r requirements.txt
```

---

## Environment 3: GRPO Training (verl)

```bash
cd verl-0.6.1

conda create -n grpo python=3.11
conda activate grpo

pip install -r requirements.txt
```

---

# 4. Fine-Grained Reward Modeling

## 4.1 Pair Construction

The reward model training data is constructed through a **three-stage pipeline**.  
All related data processing scripts are implemented in:

```
AttitudeAgent/scripts/rl/reward_model/
```

The main script contains multiple functions for different stages of the pipeline.  
Users can enable or disable specific stages by calling the corresponding functions in the `main` block.

### Stage 1: Diverse Candidate Generation

Generate multiple candidate copywriting samples for each topic using the base LLM.

Related implementation:
```
prepare_training_data_multimodel.py
```

### Stage 2: Multi-Dimensional Evaluation

Each candidate is evaluated across multiple dimensions using LLM-based judges.

Related implementation:
```
prepare_training_data_multimodel.py
```

### Stage 3: Margin-Based Pair Construction

Preference pairs are constructed based on evaluation scores with a **margin constraint** to ensure clear quality differences.

Related implementation:
```
prepare_training_data_multimodel.py
```

> **Note:** The scripts include multiple utility functions for different stages.  
> In practice, users can modify the `main` function to call the desired processing steps and comment out unused components.

---

## 4.2 Reward Model Training

We train the reward model using the **LLaMA-Factory** framework.

**Input**

- Preference pair dataset generated in the previous stage.

The training configuration file `qwen2.5_32b_rm_train_length.yaml` is already included under the `LLaMA-Factory` directory. Activate the corresponding environment and start training:

```bash
cd LLaMA-Factory
conda activate llama_factory
torchrun --standalone --nnodes=1 --nproc_per_node=8 src/train.py qwen2.5_32b_rm_train_length.yaml
```

---

# 5. Diversity-Guided Self-Refined GRPO
## 5.1 Training
This section describes how to run the baselines and the full SERGE model.

### Baselines

#### (1) **Skywork-Reward-V2 (Quality Only)**
Uses `quality_skywork.sh`:

```bash
cd verl-0.6.1/my_train/scripts
conda activate grpo
sh quality_skywork.sh
```

#### (2) **$\pi_{\text{quality}}$ (Quality Only)**

Uses `quality.sh` with entropy coefficient = 0.0:

```bash
cd verl-0.6.1/my_train/scripts
conda activate grpo
sh quality.sh
```
> **Note:** You can adjust `actor_rollout_ref.actor.entropy_coeff` in the script to control policy exploration. For this baseline, we use `0` to match the "Quality Only" configuration.


#### (3) **$\pi_{\text{quality}}$ + Entropy Regularization**

Uses `quality.sh` with the entropy coefficient set via `actor_rollout_ref.actor.entropy_coeff`.  
For this baseline, we set:

```text
actor_rollout_ref.actor.entropy_coeff=0.005
```

Example command:

```bash
cd verl-0.6.1/my_train/scripts
conda activate grpo
sh quality.sh
```


#### (4) **Quality-Diversity Reward**

Uses `quality_diversity.sh`:

```bash
cd verl-0.6.1/my_train/scripts
conda activate grpo
sh quality_diversity.sh
```

---

### Full SERGE Model
```bash
cd verl-0.6.1/my_train/scripts
conda activate grpo
sh refine_quality_diversity.sh
```

---

### Notes
1. For baselines sharing the same script (e.g., `quality.sh`), **modify the entropy or other parameters via command-line arguments** to distinguish different configurations.  
2. The scripts contain hardcoded paths specific to our environment (model paths, tokenizer paths, and deployed reward model URLs). Replace them with your own paths or URLs before running.

---

## 5.2 Inference

After training, the model can generate spoken copywriting for a given topic.  
The inference script is located at:

```
AttitudeAgent/scripts/rl/reward_model/generate_insurance.py
```

Example:

```bash
cd AttitudeAgent/scripts/rl/reward_model
conda activate ayy3.11
python generate_insurance.py
```

> **Note:** `generate_insurance.py` performs **multi-sample generation** (`n_samples=8`, `temperature=1`, `top_p=1`), producing 8 candidate copywriting samples per topic. These samples are used to evaluate the **generation diversity** of the trained policy. Diversity metrics — **self-BLEU**, **Distinct-n**, and **cosine similarity** — are computed by `AttitudeAgent/scripts/rl/reward_model/diversity/all_diversity_n_rollout_jieba.py`.

