#!/usr/bin/env sh
# Fetch the same data files that llama.cpp's helper scripts use.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
mkdir -p data
if [ ! -f data/wikitext-2-raw/wiki.test.raw ]; then
    curl -L --silent --show-error -o data/wikitext-2-raw-v1.zip \
        https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip
    tar -xf data/wikitext-2-raw-v1.zip -C data
    rm -f data/wikitext-2-raw-v1.zip
fi
if [ ! -f data/hellaswag_val_full.txt ]; then
    curl -L --silent --show-error -o data/hellaswag_val_full.txt \
        https://raw.githubusercontent.com/klosax/hellaswag_text_data/main/hellaswag_val_full.txt
fi
if [ ! -f data/winogrande-debiased-eval.csv ]; then
    curl -L --silent --show-error -o data/winogrande-debiased-eval.csv \
        https://huggingface.co/datasets/ikawrakow/winogrande-eval-for-llama.cpp/raw/main/winogrande-debiased-eval.csv
fi
echo "Data files are ready under data/."
