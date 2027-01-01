<p align="center">
  <img src="assets/banner.png" alt="ReflectLM" width="100%">
</p>

<p align="center">
  <a href="https://huggingface.co/myalla/ReflectLM-1.5B"><img src="https://img.shields.io/badge/Hugging%20Face-ReflectLM--1.5B-yellow" alt="Hugging Face model"></a>
  <a href="https://github.com/Mahanth-Maha/ReflectLM"><img src="https://img.shields.io/badge/GitHub-ReflectLM-black" alt="GitHub"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-green" alt="License"></a>
</p>

# ReflectLM

Small language models post-trained to call tools reliably, think before acting, and learn from their own mistakes.

| Stage | Model | Status |
| --- | --- | --- |
| [1. Tool calling](stage_01_ToolCallingAgent__SFT__Teacher) | ReflectLM-1.5B (Qwen2.5-1.5B-Instruct, SFT) | Released |
| 2.0 Harness, data & baselines | Qwen3.5-2B (custom XML harness, CC-BY A* paper store, eval suite) | In progress |
| 2.1 Tool calling SFT | Qwen3.5-2B (LoRA r=64 on verified tool data + harness micro-tasks) | Planned |
| 3. Tool calling GRPO | Qwen3.5-2B (RLVR with strict AST verifier) | Planned |
| 4. Research paper agent SFT | Qwen3.5-2B (filtered Qwen3.5-9B trajectories over CC-BY A* papers) | Planned |
| 5. Research paper agent GRPO | Qwen3.5-2B (multi-turn RLVR inside `PaperEnv`) | Planned |
| 6. Reflect SDPO & release | Optional self-distillation study, GGUF, public demo | Planned |

## ReflectLM-1.5B

| Benchmark | Qwen2.5-1.5B-Instruct | ReflectLM-1.5B |
| --- | --- | --- |
| BFCL non-live AST (1,000) | 83.9 | **87.4** |
| BFCL parallel calls (200) | 80.5 | **85.5** |
| NexusRaven exact match (318) | 50.3 | **53.1** |

```bash
vllm serve myalla/ReflectLM-1.5B --enable-auto-tool-choice --tool-call-parser hermes
```

Details and reproduction: [Stage 1](stage_01_ToolCallingAgent__SFT__Teacher/README.md).

## Environment Setup (Stage 2+ / Qwen3.5-2B)

Pinned runtime tested on WSL2 / Linux with NVIDIA RTX 4060 Laptop (8 GB, `sm_89`, CUDA 13.0):

- **Python:** `3.12.16`
- **Pinned core dependencies:** [`requirements.txt`](requirements.txt) (full freeze in [`requirements-lock.txt`](requirements-lock.txt))

```bash
python3.12 -m venv ~/venvs/reflectlm
source ~/venvs/reflectlm/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Optional: general anti-forgetting suite + official BFCL rescorer + Jupyter kernel
pip install lm-eval langdetect immutabledict nltk bfcl-eval ipykernel
python -m ipykernel install --user --name reflectlm --display-name "Python (reflectlm)"

# Run full tool + general evaluation suite (writes results/ and logs/)
python -m eval.run_all --model Qwen/Qwen3.5-2B --tag stock-qwen35-2b --mode quick --enforce-eager --lm-only
```

## License

Apache 2.0. Data sources keep their own licenses.
