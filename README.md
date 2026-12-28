# IEA-CDR: Interaction-Level Evidence Allocation for Cold-Start Cross-Domain Recommendation

## Environment

Tested with Python 3.9.22, NumPy 1.26.4, SciPy 1.10.1 and PyTorch 2.6.0 (CUDA 12.6). Run from the repository root.

```bash
python -m pip install numpy==1.26.4 scipy==1.10.1
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
```

For CPU, use the `cpu` PyTorch index and add `--device cpu` to the training command.

## Preprocessing

Place the downloaded Amazon 2014 `ratings_*.csv` files in `../2014amazon`, then run:

```bash
python -B preprocess.py --raw ../2014amazon --output ../data_rebuilt --seed 42
```

The script filters users and items, aligns IDs, builds both directions of each available domain pair, and writes training, validation and test files to `../data_rebuilt`.

## Run

```bash
python -B main.py --data ../data_rebuilt --direction cd_movie --seeds 2040
```

For all eight directions and five seeds:

```bash
python -B main.py --data ../data_rebuilt --direction all --seeds 2040 2041 2042 2043 2044
```
