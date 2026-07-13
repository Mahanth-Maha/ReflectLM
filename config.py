import os

MODEL_TAG = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_NICK_NAME = "qwen2.5-1.5b"




CHECKPOINT_DIR="./checkpoint"
BENCHMARKS_DIR="./benchmarks"
LOG_DIR = "./logs"
LOG_SERVER_DIR = f"{LOG_DIR}/server"

DATA_DIR="./data"
DATA_RAW_DIR=f"{DATA_DIR}/raw/"

CHECKPOINT_BASE_DIR = f"{MODEL_NICK_NAME}-base"
CHECKPOINT_FINETUNED_DIR = f"{MODEL_NICK_NAME}-finetuned-ep-"

REFLECT_VLLM_IP="0.0.0.0"
REFLECT_VLLM_PORT="8000"
REFLECT_VLLM_API_KEY="nothingheretosee"

