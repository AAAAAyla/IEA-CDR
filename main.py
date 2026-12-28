import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data import Dataset, DIRECTIONS, metrics
from model import IEA_CDR, Config


def main():
    parser = argparse.ArgumentParser(description="IEA-CDR: target-cold cross-domain recommendation")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--direction", choices=(*DIRECTIONS, "all"), default="game_video")
    parser.add_argument("--seeds", type=int, nargs="+", default=[2040])
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--neighbors", type=int, default=Config.neighbors)
    parser.add_argument("--lambda", dest="correction", type=float, default=Config.correction)
    parser.add_argument("--gamma", type=float, default=Config.gamma)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error(
            "CUDA is not available. Use --device cpu or install a CUDA-enabled PyTorch build."
        )
    directions = DIRECTIONS if args.direction == "all" else [args.direction]
    for direction in directions:
        data = Dataset.load(args.data, direction)
        results = []
        for seed in args.seeds:
            config = Config(
                seed=seed, neighbors=args.neighbors, correction=args.correction, gamma=args.gamma
            )
            print(f"Training {direction} on {args.device} with {config}", flush=True)
            model = IEA_CDR(config, args.device).fit(data)
            users, items = data.candidates("test", seed)
            scores = np.concatenate(
                [
                    model.score(users[i : i + 512], items[i : i + 512])
                    for i in range(0, len(users), 512)
                ]
            )
            result = metrics(scores)
            results.append(result)
            print(
                json.dumps(
                    dict(
                        direction=direction,
                        seed=seed,
                        retrieval_epoch=model.retrieval_epoch,
                        allocator_epoch=model.allocator_epoch,
                        test=result,
                    )
                ),
                flush=True,
            )
            del model, scores, users, items
        means = {k: 100 * float(np.mean([run[k] for run in results])) for k in results[0]}
        print(json.dumps(dict(direction=direction, mean_percent=means)), flush=True)


if __name__ == "__main__":
    main()
