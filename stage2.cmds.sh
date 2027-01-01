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

# pack -> hf dataset
mkdir -p data/hf_pack
tar -czf data/hf_pack/papers.tar.gz -C data papers/store.sqlite papers/splits.json papers/split_report.json papers/files
tar -czf data/hf_pack/bench.tar.gz -C data bench
gzip -c data/arxiv_meta/arxiv_search.sqlite > data/hf_pack/arxiv_search.sqlite.gz
hf repos create myalla/research-reflect --type dataset --private --exist-ok
hf upload myalla/research-reflect data/hf_pack data --type dataset --private --commit-message "Stage 2.0.5 - initial corpus, bench, and search db"
rm -rf data/hf_pack



# eval 

# python -m eval.download_suites --hf-bin hf
# python -m eval.build_microtasks
# hf download Qwen/Qwen3.5-2B


# python -m eval.run_all --model myalla/ReflectLM-1.5B --tag reflectlm-1.5b --adapter hermes_json --mode full --max-model-len 8192 --max-num-seqs 32 --gpu-util 0.90 --enforce-eager
python -m eval.run_all --model Qwen/Qwen3.5-2B --tag stock-qwen35-2b --adapter qwen3_xml --mode full --max-model-len 8192 --max-num-seqs 32 --gpu-util 0.90 --enforce-eager --lm-only

# lm-eval template fix re-runs
python -m eval.run_lm_eval --model Qwen/Qwen3.5-2B --tag stock-qwen35-2b --mode full --lm-only
python -m eval.run_lm_eval --model myalla/ReflectLM-1.5B --tag reflectlm-1.5b --mode full


