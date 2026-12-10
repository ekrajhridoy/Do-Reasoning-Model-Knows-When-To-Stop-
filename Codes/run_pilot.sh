#!/usr/bin/env bash
set -euo pipefail
MODEL=${MODEL:-deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B}
python 01_prepare_data.py "$@"
python 02_generate_traces.py --model "$MODEL"
python 03_extract_features.py --model "$MODEL"
python 04_train_probe.py | tee probe_log.txt
python 05_early_exit.py | tee early_exit_log.txt
