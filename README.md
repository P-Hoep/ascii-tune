# ascii-tune: SVE-ASCII Reproduction on Qwen3-0.6B

An open-source reproduction and adaptation of **SVE-ASCII** (*"Unlocking the Latent Canvas: Eliciting and Benchmarking Symbolic Visual Expression in LLMs"*, [arXiv:2603.14505](https://arxiv.org/abs/2603.14505)) tailored for **`Qwen/Qwen3-0.6B`** and runnable end-to-end on a free Google Colab T4 GPU.

## Repository Structure

```text
ascii-tune/
├── 2603.14505v1.pdf                       # Original SVE-ASCII paper
├── requirements.txt                       # Python dependencies
├── sve_ascii/
│   ├── prompts.py                         # Appendix B & C templates, Seed-and-Evolve prompts, parsers, composite score
│   ├── render.py                          # Monospace PIL renderer R(a_i) -> I_i
│   ├── dataset.py                         # Public ASCII art loaders, cleaning, splitting, bidirectional SFT formatting
│   ├── seed_and_evolve.py                 # 3-stage Seed-and-Evolve synthesis pipeline (Section 3.1)
│   ├── evaluator.py                       # Offline heuristic/exact metrics + VLM-as-Judge (Appendix C.1 & C.2)
│   └── trainer.py                         # Qwen3-0.6B assistant-only SFT trainer (full-param & LoRA) + inference
├── scripts/
│   ├── prepare_data.py                    # Download, clean, deduplicate & split dataset + benchmark
│   ├── seed_and_evolve.py                 # Optional Gemini/OpenAI VLM data expansion
│   ├── train.py                           # Fine-tune Qwen3-0.6B (joint / generation_only / understanding_only)
│   ├── evaluate.py                        # Benchmark evaluation (offline + optional VLM-as-Judge)
│   └── inference.py                       # CLI demo for generation & understanding
├── notebooks/
│   └── SVE_ASCII_Qwen3_0_6B_Colab.ipynb   # End-to-end Google Colab notebook
└── tests/
    └── test_pipeline.py                   # Unit tests
```

## Public Datasets Used

Since the paper's `ASCIIArt-7K` and `ASCIIArt-Bench` were not released, this repo uses two verified **human-drawn symbolic line-art** datasets (avoiding bitmap-shaded image conversions):
1. **[`apehex/ascii-art`](https://huggingface.co/datasets/apehex/ascii-art)** (`asciiart` config, ~5,293 pieces from `asciiart.eu`)
2. **[`KerryLuo/ASCIIBench`](https://github.com/ASCIIBench/ASCIIBench)** (`final_dataset.jsonl`, ~5,135 class-labeled pieces across 752 classes, MIT license)

You can optionally expand the cleaned seed pool using the paper's 3-stage **Seed-and-Evolve** pipeline (`scripts/seed_and_evolve.py`).

## Quick Start

### Option A: Google Colab (Recommended)
Open [`notebooks/SVE_ASCII_Qwen3_0_6B_Colab.ipynb`](notebooks/SVE_ASCII_Qwen3_0_6B_Colab.ipynb) in Google Colab with a **T4 GPU** (16 GB VRAM). Full-parameter fine-tuning of `Qwen/Qwen3-0.6B` runs smoothly in FP16/BF16 with gradient checkpointing.

### Option B: CLI Workflow
```bash
pip install -r requirements.txt

# 1. Download, clean, and split data into train + ASCIIArt-Bench subsets
python scripts/prepare_data.py --sources apehex asciibench --output-dir data

# 2. (Optional) Expand seeds with Seed-and-Evolve (requires GEMINI_API_KEY)
python scripts/seed_and_evolve.py --seeds-jsonl data/train_seeds.jsonl --output-jsonl data/evolved_samples.jsonl --max-seeds 100

# 3. Train Qwen3-0.6B (full-parameter by default; add --use-lora for LoRA)
python scripts/train.py --train-jsonl data/train_sft_joint.jsonl --output-dir outputs/sve_ascii_qwen3_0.6b --epochs 4 --lr 3e-5

# 4. Evaluate (offline metrics always run; add --judge-provider gemini for Appendix C VLM-as-Judge)
python scripts/evaluate.py --model-path outputs/sve_ascii_qwen3_0.6b/final --benchmark-dir data/benchmark --output-dir eval_results/finetuned

# 5. Interactive generation
python scripts/inference.py --model-path outputs/sve_ascii_qwen3_0.6b/final --mode generate --prompt "Draw a cute ASCII art cat."
```

## Key Adaptations for Qwen3-0.6B
- **Disabling Thinking Mode (`enable_thinking=False`)**: Qwen3 models default to emitting `<think>...</think>` chains. Both training tokenization and inference explicitly disable thinking mode so outputs adhere cleanly to `<art>...</art>` and direct labels.
- **Assistant-Only Loss Masking**: Prompt tokens are masked to `-100`, matching Equation (5) of the paper.
- **Overfitting Mitigation**: Instead of the paper's 10 epochs at global batch size 2 (which produced a large Recall-vs-Generalization gap), defaults use effective batch size 16, cosine LR (`3e-5`), and 4 epochs with Category Selection included in joint training.