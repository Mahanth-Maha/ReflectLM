exit 


conda activate agent_client

nohup python Phase_02_Agent_02_Orchestrator.py \
  --port 8000 --model_name qwen2.5-1.5b-finetuned-ep-001 \
  --query "What's the weather in Paris right now?" \
  > logs/Agent/02_02_Orches_01.log 2>&1 &

cat logs/Agent/02_02_Orches_01.log