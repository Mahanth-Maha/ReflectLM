#!/bin/bash
set -e

MODEL="Qwen/Qwen2.5-14B-Instruct"
GPUS="0 1 2 3"
BASE_PORT=${2:-8010}
N_TARGET=${1:-20000}
TOOLS_CATALOG="tools/tools_catalog.json"
OUT="data/raw/synthetic_apigen_style.jsonl"
TAG="teacher_$(date +%Y%m%d_%H%M%S)"

mkdir -p logs/server logs/gen logs/server/.state

echo "=== Step 1: Launching teacher pool (tag=$TAG) ==="
python Phase_01_FineTune_03_Serve_Teacher_Pool.py \
    --model "$MODEL" --gpus $GPUS --base_port "$BASE_PORT" \
    --tag "$TAG"

PORTS=$(python -c "
import json
state = json.load(open('logs/server/.state/${TAG}.json'))
print(' '.join(str(i['port']) for i in state['instances']))
")

echo "=== Step 2: Launching synthetic data generation (nohup, detached) ==="
GEN_LOG="logs/gen/synthetic_$(date +%Y%m%d_%H%M%S).log"

nohup python Phase_01_FineTune_04_Generate_Synthetic_Dataset.py \
    --ports $PORTS \
    --teacher_model "$MODEL" \
    --tools_catalog "$TOOLS_CATALOG" \
    --n_target "$N_TARGET" --batch_size 500 --concurrency 32 \
    --min_quality_score 4 \
    --out "$OUT" \
    --verbose \
    > "$GEN_LOG" 2>&1 &

echo $! > logs/gen/synthetic.pid

echo "Generation running in background."
echo "  PID     : $(cat logs/gen/synthetic.pid)"
echo "  Log     : $GEN_LOG"
echo "  Output  : $OUT"
echo ""
echo "Monitor with: tail -f $GEN_LOG"
echo "Stop generation with: kill \$(cat logs/gen/synthetic.pid)"
echo "Stop teacher pool with: python Phase_01_FineTune_03_Serve_Teacher_Pool.py --kill --tag $TAG"




### SINGLE GPU COMMANDS USED:


# python Phase_01_FineTune_03_01_SingleGPU_Serve_Teacher_Pool.py --model Qwen/Qwen2.5-14B-Instruct --gpu 1 --port 8010


# # 


# nohup python Phase_01_FineTune_04_Generate_Synthetic_Dataset.py \
#   --ports 8010 \
#   --teacher_model Qwen/Qwen2.5-14B-Instruct \
#   --tools_catalog tools/tools_catalog.json \
#   --n_target 100000 --batch_size 250 --concurrency 16 \
#   --min_quality_score 4 \
#   --out data/raw/synthetic_apigen_style.jsonl \
#   > logs/gen/synthetic_data_gen.log 2>&1 &

# nohup sh -c 'sleep 20h && kill 873814' >/dev/null 2>&1 &