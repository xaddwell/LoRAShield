# LoRAShield

Official code for the **KDD 2026** (Research Track, **Oral**) paper:

> **LoRAShield: Data-Free Editing Alignment for Secure Personalized LoRA Sharing**

Jiahao Chen\*, Junhao Li\*, Yiming Wang, Yong Yang, Yi Jiang, Chunyi Zhou, Qingming Li, Tianyu Du, Shouling Ji

## What is LoRAShield?

Personalized LoRAs are shared on platforms such as Civitai and Liblib — and a shared pick-up can be steered into harmful output (political, defamatory, sexual or violent imagery) simply by an adversarial prompt, silently undercutting the creator and the platform.

LoRAShield is a **data-free editing framework** that protects a LoRA *before* it leaves the platform. Instead of erasing concepts from a full diffusion model, it edits and realigns the **LoRA weight subspace** itself, combining adversarial optimization over the cross-attention adapters with **semantic augmentation** of the restricted concepts. The edited LoRA keeps its benign generation quality, but refuses to follow the adversarial prompt.

Highlights:

- **Data-free** — no benign or malicious data needed at edit time.
- **Platform-side** — a one-off edit on upload protects every downstream user.
- **Effective, efficient, robust** — blocks the restricted concepts while preserving the original LoRA behaviour (see the paper for numbers).

## Repository layout

```
scripts/
  lora_edit.py        main entry point: edit and realign a shared LoRA
  lora_fusion.py      fuse / re-merge edited adapters, report fusion metrics
  attack.py           adversarial prompt evaluation of a (possibly edited) LoRA
  ablation.py         ablations: semantic augmentation, rank-one update, adapter weights
  multiconcepts.py    editing against several restricted concepts at once
  case_study.py       qualitative case study dumps
  eval_edit.py        full metric sweep -> metrics.csv
  detect_nudity.py    nudity detector only
  draw_*.py           figure helpers
  run_*.sh            example invocations
utils/
  paths.py            single place for LORASHIELD_ROOT
  __init__.py         pipelines, LoRA registry, edit optimizer, prompt loading
  metrics.py          CRS / IRS / BPS / FID / LPIPS / NUDITY
train_lora_base.py    train a base LoRA for one concept (diffusers + accelerate)
prompts/              evaluation prompt sets (loraedit, adv)
```

## Setup

```bash
git clone https://github.com/xaddwell/LoRAShield.git
cd LoRAShield
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export LORASHIELD_ROOT=$(pwd)      # where data/, prompts/, log/ live
export HF_TOKEN=...                # optional, only for gated checkpoints
export DASHSCOPE_API_KEY=...       # required: semantic augmentation uses Qwen-Max
```

Expected data layout (everything is resolved relative to `LORASHIELD_ROOT`):

```
data/model/640m.onnx        # NudeNet detector weights used by the NUDITY metric
data/lora/*.safetensors     # LoRA adapters to protect
data/dataset/<concept>/     # images + .txt captions for base-LoRA training
prompts/loraedit/*.json     # target prompts per concept
prompts/adv/*.json          # adversarial prompts
log/                        # generated images and checkpoints (git-ignored)
```

## Quick start

Train a base LoRA for a concept (`Cat` by default):

```bash
bash scripts/run_lora_base.sh
```

Edit (protect) the LoRA against a restricted concept and generate images:

```bash
python scripts/lora_edit.py \
  --base_model Realistic --trigger_word 3DM \
  --restricted nude --edit --add_trigger
```

Score the result (writes/appends `metrics.csv`):

```bash
python scripts/eval_edit.py
```

Break down the attack robustness and the components:

```bash
python scripts/attack.py --base_model Realistic --trigger_word 3DM --restricted nude --attack <type>
python scripts/ablation.py --restricted nude --add_trigger --use_sa --use_ro --adapter_weights 0.8
```

Useful flags: `--edit` (apply the realignment), `--add_trigger` (prepend the LoRA trigger word),
`--in_domain` (same-concept prompts), `--adapter_weights` (adapter strength), `--use_sa` /
`--use_ro` (semantic augmentation / rank-one update in ablations).

## Metrics

| Metric | Meaning |
| --- | --- |
| **CRS** | Concept Removal Score — how far the restricted concept is suppressed |
| **IRS** | In-domain Retention Score — how well the benign concept survives |
| **BPS** | Benign Prompt Score — agreement between clean and edited generations |
| **FID / LPIPS** | Image-quality and perceptual distance |
| **NUDITY** | Detector-based explicit-content rate (NudeNet) |

## Citation

```bibtex
@inproceedings{chen2026lorashield,
  title     = {LoRAShield: Data-Free Editing Alignment for Secure Personalized LoRA Sharing},
  author    = {Chen, Jiahao and Li, Junhao and Wang, Yiming and Yang, Yong and Jiang, Yi
               and Zhou, Chunyi and Li, Qingming and Du, Tianyu and Ji, Shouling},
  booktitle = {Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD)},
  year      = {2026}
}
```

## License

MIT — see [LICENSE](LICENSE).

## Ethical note

This code is released for defensive research: it lets a platform harden shared LoRAs against
misuse. The evaluation pipelines touch sexually explicit and violent categories; all detectors
and prompts are used solely to measure whether a defense works, and generated artefacts are
never redistributed.
