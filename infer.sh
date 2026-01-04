cd /path/to/FAS

python --nproc_per_node=8 --rdzv_endpoint="localhost:29700" infer/FAS_infer.py
# torchrun --nproc_per_node=8 --rdzv_endpoint="localhost:29701" infer/FAS_eval.py