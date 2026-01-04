cd /path/to/FAS

torchrun --nproc_per_node=8 --rdzv_endpoint="localhost:29500" train_fusion.py --config configs/FAS.yaml

