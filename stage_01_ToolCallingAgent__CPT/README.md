# Stage 1: ReflectLM-1.5B

Full fine-tune of Qwen2.5-1.5B-Instruct for function calling. It uses the standard Qwen tool format, so it works with `tools=` in Transformers and the vLLM `hermes` parser.

Weights: [huggingface.co/myalla/ReflectLM-1.5B](https://huggingface.co/myalla/ReflectLM-1.5B)

## Results

Same prompt (native Qwen tool template), greedy decoding, bf16 and the same strict scorer for both models.

| BFCL non-live AST | Qwen2.5-1.5B-Instruct | ReflectLM-1.5B |
| --- | --- | --- |
| Simple (400) | 90.2 | **93.8** |
| Multiple (200) | 86.5 | **89.0** |
| Parallel (200) | 80.5 | **85.5** |
| Parallel multiple (200) | 78.5 | **81.5** |
| **Average** | 83.9 | **87.4** |
| Average, official `bfcl_eval` checker | 83.7 | **87.2** |

| NexusRaven (318) | Qwen2.5-1.5B-Instruct | ReflectLM-1.5B |
| --- | --- | --- |
| Exact call match | 50.3 | **53.1** |
| Function selection | 84.3 | **84.6** |

That is 22% fewer errors on BFCL non-live AST and 26% fewer on parallel calls. Generations and reports are in [`benchmarks/`](benchmarks).

## Training

| | |
| --- | --- |
| Method | Full fine-tune, TRL `SFTTrainer`, assistant-only loss |
| Data | 214,603 examples, about 72M tokens: 65% synthetic tool use (Qwen2.5-14B teacher), 25% [xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k), 5% [OpenMathReasoning](https://huggingface.co/datasets/nvidia/OpenMathReasoning), 5% [OpenHermes-2.5](https://huggingface.co/datasets/teknium/OpenHermes-2.5) |
| Schedule | 1 epoch, lr 2e-5 cosine, batch 32, max length 2,048, bf16 |
| Result | validation loss 0.447, token accuracy 85.5% |

## Reproduce

Run from this folder.

```bash
pip install -r vllm_requirements.txt
python Phase_01_FineTune_07_BFCL_BenchMark_01_Download.py --out_dir data/bench/bfcl
python Phase_01_FineTune_07_BFCL_BenchMark_02_Run.py --model myalla/ReflectLM-1.5B --tag reflectlm-1.5b \
  --prompt-style native --categories BFCL_v3_simple BFCL_v3_multiple BFCL_v3_parallel BFCL_v3_parallel_multiple
hf download Nexusflow/NexusRaven_API_evaluation --repo-type dataset --local-dir data/bench/nexusraven
python Phase_01_FineTune_07_BFCL_BenchMark_03_Extra.py --model myalla/ReflectLM-1.5B --tag reflectlm-1.5b --suites nexusraven
pip install bfcl-eval soundfile && python scripts/official_rescore.py
python tests/test_bfcl_ast.py && python tests/test_gold_selfcheck.py
```
