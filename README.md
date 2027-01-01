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
| [1. Tool calling](stage_01_ToolCallingAgent__CPT) | ReflectLM-1.5B (Qwen2.5-1.5B-Instruct, SFT) | Released |
| 2. Research paper agent | Qwen3.5-2B (SFT, GRPO, self-distillation) | In progress |

## ReflectLM-1.5B

| Benchmark | Qwen2.5-1.5B-Instruct | ReflectLM-1.5B |
| --- | --- | --- |
| BFCL non-live AST (1,000) | 83.9 | **87.4** |
| BFCL parallel calls (200) | 80.5 | **85.5** |
| NexusRaven exact match (318) | 50.3 | **53.1** |

```bash
vllm serve myalla/ReflectLM-1.5B --enable-auto-tool-choice --tool-call-parser hermes
```

Details and reproduction: [Stage 1](stage_01_ToolCallingAgent__CPT/README.md).

## License

Apache 2.0. Data sources keep their own licenses.
