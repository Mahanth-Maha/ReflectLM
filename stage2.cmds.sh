#!/usr/bin/env bash

exit 



# env
python3.12 -m venv ~/venvs/reflectlm
source ~/venvs/reflectlm/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install lm-eval langdetect immutabledict nltk bfcl-eval ipykernel
python -m ipykernel install --user --name reflectlm --display-name "Python (reflectlm)"




# # arxiv data
# mkdir -p data/arxiv_meta
# curl -fL -C - -o data/arxiv_meta/arxiv.zip https://www.kaggle.com/api/v1/datasets/download/Cornell-University/arxiv
# unzip -o data/arxiv_meta/arxiv.zip -d data/arxiv_meta/
# rm -f data/arxiv_meta/arxiv.zip

# db (search)
python scripts/data/build_search_db.py
python scripts/data/build_search_db.py --query "Attention Is All You Need" --limit 5

# data prep 
python scripts/data/select_papers.py
python scripts/data/fetch_and_parse.py --delay 4.0
python scripts/data/build_splits.py
# tar --zstd -cf data/papers.tar.zst -C data papers/store.sqlite papers/splits.json papers/split_report.json papers/files
# hf upload <your-user>/researchreflect-papers data/papers.tar.zst --type dataset --private



# eval 

# python -m eval.download_suites --hf-bin hf
# python -m eval.build_microtasks
# hf download Qwen/Qwen3.5-2B


# python -m eval.run_all --model stage_01_ToolCallingAgent__SFT__Teacher/checkpoint/release/ReflectLM-1.5B --tag reflectlm-1.5b --adapter hermes_json --mode full --max-model-len 8192 --max-num-seqs 32 --gpu-util 0.90 --enforce-eager
python -m eval.run_all --model Qwen/Qwen3.5-2B --tag stock-qwen35-2b --adapter qwen3_xml --mode full --max-model-len 8192 --max-num-seqs 32 --gpu-util 0.90 --enforce-eager --lm-only


