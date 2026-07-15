# ReflectLM: Building a Small LLM into a Thinking, Tool-Calling, Multi-Agent Research Assistant

A lightweight, fully open-source based AI research assistant built on **Qwen 2.5 1.5B**, fine-tuned with **Synthetic LLM Generated DataSet**, **APIGen**, **OpenThoughts/OpenMathReasoning TIR**, and **OpenHermes 2.5**. The system combines structured reasoning, reliable tool calling, multi-agent orchestration, Retrieval-Augmented Generation (RAG), and open academic APIs to deliver accurate, explainable, and citation-backed research assistance with significantly reduced hallucinations.


## Phase 0: Setup 

### environments 

> Serve stock Qwen2.5-1.5B-Instruct first:

1. **Create vllm ENV**

```bash
# conda deactivate
# conda env remove --name agent_vllm -y

conda create --name agent_vllm python==3.12 -y

conda activate agent_vllm

conda install -c anaconda ipykernel -y
python -m ipykernel install --user --name agent_vllm --display-name "agent_vllm"

# Specifically for cuda 12.4 since they removed support for cuda 12.4 from v0.9.0 ->  https://github.com/vllm-project/vllm/releases/tag/v0.9.0
pip install vllm==0.8.5
```


2. **Create Client ENV**

```bash
# conda deactivate
# conda env remove --name agent_client -y

conda create --name agent_client python==3.12 -y

conda activate agent_client

conda install -c anaconda ipykernel -y

python -m ipykernel install --user --name agent_client --display-name "agent_client"

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

pip install -r client_requirements.txt
```


3. **Serve**
```bash 
vllm serve Qwen/Qwen2.5-1.5B-Instruct --port 8000 --dtype bfloat16
```


env's
1. vllm 
    > conda activate agent_vllm
    * for serving
    * for checkpointing
    * for data-mixing
    * for finetuning
    
2. vllm 
    > conda activate agent_client
    * for end user simulation
    * for Orchestration 
    * for Workflow's


## Phase 1: Fine-Tuning the Foundation Model

### Goal
Transform a lightweight open-source LLM into a model capable of:
* Structured reasoning
* Reliable tool calling
* High-quality conversational responses

### Plan - Decisions

| Component                                         | Formula              | Value for 1.5B params |
| ------------------------------------------------- | -------------------- | --------------------- |
| Weights (bf16)                                    | P × 2 bytes          | ~3 GB                 |
| Gradients (bf16)                                  | P × 2 bytes          | ~3 GB                 |
| Optimizer states (AdamW, fp32 momentum+variance)  | P × 8 bytes          | ~12 GB                |
| Fixed total                                       | P × 12 bytes         | ~18 GB apxml          |
| Activations (varies with batch size × seq length) | quadratic in seq len | +4-8 GB typical       |



## Phase 2:  Building the Single-Agent Tool-Calling Assistant

### Goal
Develop a conversational AI assistant that uses the fine-tuned model together with external tools to answer user queries accurately.



## Phase 3: Multi-Agent Architecture Using LangChain

### Goal
Extend the single-agent assistant into a collaborative multi-agent system where specialized agents work together to improve response quality.



## Phase 4: AI Research Assistant with RAG

### Goal
Build a specialized research assistant capable of searching, retrieving, understanding, and summarizing scientific literature.
