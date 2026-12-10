#!/usr/bin/env bash
set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen3-1.7B}
python 01_prepare_data.py "$@"
python 02_generate_traces.py --model "$MODEL"
python 03_extract_features.py --model "$MODEL"
python 04_train_probe.py | tee probe_log.txt
python 05_early_exit.py | tee early_exit_log.txt
