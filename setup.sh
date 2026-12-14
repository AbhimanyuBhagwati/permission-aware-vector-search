#!/bin/bash
# Download everything the programs need. Safe to run again: finished files are kept.
set -eo pipefail
cd "$(dirname "$0")"
get() { [ -s "$2" ] || { mkdir -p "$(dirname "$2")"; echo "get $2"; curl -fL --retry 5 --progress-bar -o "$2.part" "$1"; mv "$2.part" "$2"; }; }
model() { for f in config.json tokenizer.json model.safetensors; do get "https://huggingface.co/$1/resolve/main/$f" "models/$(basename "$1")/$f"; done; }
python3 -m venv envs/py; envs/py/bin/pip install -q numpy pyarrow matplotlib faiss-cpu
B=https://huggingface.co/datasets/maloyan/wikipedia-22-12-en-embeddings-all-MiniLM-L6-v2/resolve/main/data
for f in 00000-of-00145-437d77a320cee9e2 00001-of-00145-beb4b763edbf2d15 00002-of-00145-d5bc0bc683db90c9 00003-of-00145-fa4500dd3923cd20 00004-of-00145-cce7d17c819c388a; do
  get $B/train-$f.parquet data/wiki/train-$f.parquet; done   # 3.0 GB
[ -s data/wiki/queries.vec ] || envs/py/bin/python experiments/prepare.py   # writes another 1.7 GB
