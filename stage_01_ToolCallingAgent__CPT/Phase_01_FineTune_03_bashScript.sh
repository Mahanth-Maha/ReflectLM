#!/bin/bash
exit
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
python Phase_01_FineTune_03_01_SingleGPU_Serve_Teacher_Pool.py --kill --tag teacher_20260714_210857


nohup python Phase_01_FineTune_04_Generate_Synthetic_Dataset.py \
  --ports 8010 \
  --teacher_model Qwen/Qwen2.5-14B-Instruct \
  --tools_catalog tools/tools_catalog.json \
  --n_target 100000 --batch_size 250 --concurrency 16 \
  --min_quality_score 4 --verbose \
  --out data/raw/synthetic_apigen_style.jsonl \
  > logs/gen/synthetic_data_gen.log 2>&1 &

# nohup sh -c 'sleep 20h && kill 1464138' >/dev/null 2>&1 &

nohup python Phase_01_FineTune_04_Generate_Synthetic_Dataset.py \
  --ports 8010 \
  --teacher_model Qwen/Qwen2.5-14B-Instruct \
  --tools_catalog tools/tools_catalog.json \
  --n_target 100000 --batch_size 250 --concurrency 16 \
  --max_rounds 1000 \
  --min_quality_score 4 \
  --out data/raw/synthetic_apigen_style_2.jsonl \
  > logs/gen/synthetic_data_gen_2.log 2>&1 &


# python Phase_01_FineTune_03_01_SingleGPU_Serve_Teacher_Pool.py --model Qwen/Qwen2.5-14B-Instruct --gpu 0 --port 8011

nohup python Phase_01_FineTune_04b_Generate_Negative_Examples.py \
  --ports 8011 --teacher_model Qwen/Qwen2.5-14B-Instruct \
  --tools_catalog tools/tools_catalog.json \
  --n_target 15000 --batch_size 160 --concurrency 8 \
  --min_quality_score 4 \
  --max_rounds 1000 \
  --out data/raw/synthetic_no_tool.jsonl \
  > logs/gen/synthetic_data_neg_gen.log 2>&1 &

  
nohup python Phase_01_FineTune_04b_Generate_Negative_Examples.py \
  --ports 8011 --teacher_model Qwen/Qwen2.5-14B-Instruct \
  --tools_catalog tools/tools_catalog.json \
  --n_target 15000 --batch_size 160 --concurrency 8 \
  --min_quality_score 4 \
  --max_rounds 1000 \
  --out data/raw/synthetic_no_tool_2.jsonl \
  > logs/gen/synthetic_data_neg_gen_2.log 2>&1 &


nohup python Phase_01_FineTune_04b_Generate_Negative_Examples.py \
  --ports 8010 --teacher_model Qwen/Qwen2.5-14B-Instruct \
  --tools_catalog tools/tools_catalog.json \
  --n_target 2500 --batch_size 100 --concurrency 8 \
  --min_quality_score 3 \
  --max_rounds 5000 \
  --out data/raw/synthetic_no_tool_3.jsonl \
  > logs/gen/synthetic_data_neg_gen_3.log 2>&1 &

nohup python Phase_01_FineTune_04b_Generate_Negative_Examples.py \
  --ports 8011 --teacher_model Qwen/Qwen2.5-14B-Instruct \
  --tools_catalog tools/tools_catalog.json \
  --n_target 10000 --batch_size 250 --concurrency 32 \
  --min_quality_score 3 \
  --max_rounds 5000 \
  --out data/raw/synthetic_no_tool_4.jsonl \
  > logs/gen/synthetic_data_neg_gen_4.log 2>&1 &


nohup python Phase_01_FineTune_04b_Generate_Negative_Examples.py \
  --ports 8011 --teacher_model Qwen/Qwen2.5-14B-Instruct \
  --tools_catalog tools/tools_catalog.json \
  --n_target 20000 --batch_size 250 --concurrency 16 \
  --min_quality_score 3 \
  --max_rounds 5000 \
  --out data/raw/synthetic_no_tool_5.jsonl \
  > logs/gen/synthetic_data_neg_gen_5.log 2>&1 &




# C - API GEN

nohup python Phase_01_FineTune_04c_Generate_Thoughts_APIGen.py \
  --in_path data/raw/apigen.jsonl \
  --out_path data/raw/apigen_with_think.jsonl \
  --ports 8011 --teacher_model Qwen/Qwen2.5-14B-Instruct \
  --concurrency 8 --limit 60000 --batch_size 160 \
  > logs/gen/apigen_think_gen.log 2>&1 &




tail -f logs/gen/synthetic_data_gen_2.log

tail -f logs/gen/synthetic_data_neg_gen_3.log 
tail -f logs/gen/synthetic_data_neg_gen_4.log 

# tail -f logs/gen/apigen_think_gen.log

# cat logs/gen/synthetic_data_gen.log | grep "accept"  | tail
# cat logs/gen/synthetic_data_gen_2.log | grep "accept" | tail
# cat logs/gen/synthetic_data_gen_3.log | grep "accept" | tail
cat logs/gen/synthetic_data_gen_5.log | grep "accept" | tail

# cat logs/gen/synthetic_data_neg_gen.log | grep "accept" | tail
# cat logs/gen/synthetic_data_neg_gen_2.log | grep "accept" | tail 
# cat logs/gen/synthetic_data_neg_gen_3.log | grep "accept" | tail 
# cat logs/gen/synthetic_data_neg_gen_4.log | grep "accept" | tail
cat logs/gen/synthetic_data_neg_gen_5.log | grep "accept" | tail
 
# tail -f logs/gen/synthetic_data_neg_gen_3.log -n 10000 | grep --line-buffered "accept"
# tail -f logs/gen/synthetic_data_neg_gen_4.log -n 500 | grep --line-buffered "accept"
tail -f logs/gen/synthetic_data_neg_gen_5.log -n 500 | grep --line-buffered "accept"


# cat logs/gen/apigen_think_gen.log | wc 

nohup python Phase_01_FineTune_04_Generate_Synthetic_Dataset.py \
  --ports 8010 \
  --teacher_model Qwen/Qwen2.5-14B-Instruct \
  --tools_catalog tools/tools_catalog.json \
  --n_target 100000 --batch_size 250 --concurrency 32 \
  --max_rounds 100000 \
  --min_quality_score 4 \
  --out data/raw/synthetic_apigen_style_2.jsonl \
  > logs/gen/synthetic_data_gen_2.log 2>&1 &``

nohup python Phase_01_FineTune_04_Generate_Synthetic_Dataset.py \
  --ports 8011 \
  --teacher_model Qwen/Qwen2.5-14B-Instruct \
  --tools_catalog tools/tools_catalog.json \
  --n_target 50000 --batch_size 250 --concurrency 32 \
  --max_rounds 10000 \
  --min_quality_score 4 \
  --out data/raw/synthetic_apigen_style_3.jsonl \
  > logs/gen/synthetic_data_gen_3.log 2>&1 &


nohup python Phase_01_FineTune_04_Generate_Synthetic_Dataset.py \
  --ports 8011 \
  --teacher_model Qwen/Qwen2.5-14B-Instruct \
  --tools_catalog tools/tools_catalog.json \
  --n_target 50000 --batch_size 250 --concurrency 16 \
  --max_rounds 10000 \
  --min_quality_score 4 \
  --out data/raw/synthetic_apigen_style_5.jsonl \
  > logs/gen/synthetic_data_gen_5.log 2>&1 &








tail -f logs/gen/synthetic_data_gen_5.log -n 500 | grep --line-buffered "accept"

tail -f logs/gen/synthetic_data_neg_gen_5.log -n 500 | grep --line-buffered "accept"


nohup python Phase_01_Finetune_04z_CleanData.py > logs/scripts/01_04z_CleanData.log 2>&1 &


nohup python Phase_01_FineTune_05_DataMix_Script.py \
    --clean_dir data/clean \
    --out_dir data/final \
    --apigen_pct 0.25 --synthetic_pct 0.65 --openmath_pct 0.05 --hermes_pct 0.05 \
    --validation_frac 0.05 \
    --seed 24004 \
    > logs/scripts/01_05_Data_Mix.log 2>&1 &


CUDA_VISIBLE_DEVICES=1 nohup python Phase_01_FineTune_06_Finetune.py \
    --train_path data/final/train.jsonl \
    --val_path data/final/val.jsonl \
    --model_name Qwen/Qwen2.5-1.5B-Instruct \
    --output_dir checkpoint/finetune_3_epochs \
    --max_length 2048 \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 4 \
    --learning_rate 2e-5 \
    --num_train_epochs 3 \
    --warmup_ratio 0.03 \
    --eval_steps 200 \
    --save_steps 200 \
    --logging_steps 10 \
    > logs/gen/01_06_Finetune_01.log 2>&1 &

# Monitor with:
tail -f logs/gen/01_06_Finetune_01.log 

tensorboard --logdir checkpoint/finetune_3_epochs/tb_logs 

nohup bash ./scripts/copy_checkpoint.sh > ./logs/scripts/copy_ep_2_01-06-ft.log 2>&1 &
# python Phase_01_FineTune_07_BFCL_BenchMark_01_Download.py --out_dir data/bench/bfcl 


python -m scripts.get_serve_cmd --checkpoint finetuned --ep 0
nohup python Phase_01_FineTune_07_BFCL_BenchMark_02_Run.py \
    --port 8000 --model_name qwen2.5-1.5b-finetuned-ep-000 \
    --bfcl_dir data/bench/bfcl \
    --out_dir benchmarks/bfcl_finetuned-ep-000 \
    --concurrency 8 --max_tokens 512 \
    > logs/scripts/01_07_BenchMark_ep_00.log 2>&1 &

tail -f logs/scripts/01_07_BenchMark_ep_00.log

python -m scripts.get_serve_cmd --checkpoint finetuned --ep 1
nohup python Phase_01_FineTune_07_BFCL_BenchMark_02_Run.py \
    --port 8000 --model_name qwen2.5-1.5b-finetuned-ep-001 \
    --bfcl_dir data/bench/bfcl \
    --out_dir benchmarks/bfcl_finetuned-ep-001 \
    --concurrency 8 --max_tokens 512 \
    > logs/scripts/01_07_BenchMark_ep_01.log 2>&1 &

tail -f logs/scripts/01_07_BenchMark_ep_01.log


python -m scripts.get_serve_cmd --checkpoint finetuned --ep 2

nohup python Phase_01_FineTune_07_BFCL_BenchMark_02_Run.py \
    --port 8000 --model_name qwen2.5-1.5b-finetuned-ep-002 \
    --bfcl_dir data/bench/bfcl \
    --out_dir benchmarks/bfcl_finetuned-ep-002 \
    --concurrency 8 --max_tokens 512 \
    > logs/scripts/01_07_BenchMark_ep_02.log 2>&1 &

tail -f logs/scripts/01_07_BenchMark_ep_02.log



