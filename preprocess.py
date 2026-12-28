import argparse
import csv
import gzip
import json
import random
from array import array
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


CATEGORIES = {
    "cd": "CDs_and_Vinyl",
    "movie": "Movies_and_TV",
    "cell": "Cell_Phones_and_Accessories",
    "electronic": "Electronics",
    "cloth": "Clothing_Shoes_and_Jewelry",
    "sport": "Sports_and_Outdoors",
    "game": "Toys_and_Games",
    "video": "Video_Games",
}
RATINGS = {str(i) for i in range(1, 6)} | {f"{i}.0" for i in range(1, 6)}
PAIRS = ("cd_movie", "cell_electronic", "cloth_sport", "game_video")


def locate(root, domain):
    name = "ratings_" + CATEGORIES[domain] + ".csv"
    for path in (root / name, root / (name + ".gz")):
        if path.is_file() and not any(
            Path(str(path) + ext).exists() for ext in (".crdownload", ".part", ".tmp")
        ):
            return path
    return None


def read_ratings(path, users, items):
    before = path.stat()
    pairs = array("Q")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        for line, fields in enumerate(csv.reader(stream), 1):
            if not fields:
                continue
            if len(fields) != 4:
                raise ValueError(f"{path.name}:{line}: expected user,item,rating,timestamp")
            user, item, rating, timestamp = (s.strip() for s in fields)
            if (
                not pairs
                and user.lower() in {"user", "userid", "user_id", "reviewerid"}
                and item.lower() in {"item", "itemid", "item_id", "asin"}
            ):
                continue
            if not user or not item or not timestamp.isdigit() or rating not in RATINGS:
                raise ValueError(f"{path.name}:{line}: invalid or incomplete rating")
            uid = users.setdefault(user, len(users))
            iid = items.setdefault(item, len(items))
            pairs.append((uid << 32) | iid)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"Input changed while reading: {path.name}")
    if not pairs:
        raise ValueError(f"No ratings in {path.name}")
    keys = np.unique(np.frombuffer(pairs, dtype=np.uint64))
    rows = np.column_stack((keys >> 32, keys & 0xFFFFFFFF)).astype(np.int32)
    print(f"{path.name}: {len(pairs):,} ratings, {len(rows):,} unique pairs", flush=True)
    return rows, len(pairs)


def prune(domains, column, minimum, size):
    remove = np.zeros(size, dtype=bool)
    for rows in domains:
        count = np.bincount(rows[:, column], minlength=size)
        remove |= (count > 0) & (count < minimum)
    return [rows[~remove[rows[:, column]]] for rows in domains]


def filter_pair(rows, n_users, n_items):
    domains = [a[np.bincount(a[:, 1])[a[:, 1]] >= 10] for a in rows]
    domains = prune(domains, 0, 5, n_users)
    domains = prune(domains, 1, 5, n_items)
    if any(len(a) == 0 for a in domains):
        raise ValueError("No interactions left in a domain after filtering")
    active = np.union1d(domains[0][:, 0], domains[1][:, 0])
    sizes = []
    for a in domains:
        a[:, 0] = np.searchsorted(active, a[:, 0])
        catalog, inverse = np.unique(a[:, 1], return_inverse=True)
        a[:, 1] = inverse
        sizes.append(len(catalog))
    return domains, len(active), sizes


def split_pair(domains, seed):
    overlap = np.intersect1d(domains[0][:, 0], domains[1][:, 0])
    step = len(overlap) // 10
    if 8 * step <= 50:
        raise ValueError(
            f"Only {len(overlap)} overlapping users; need at least 70 for top-50 retrieval after splitting"
        )
    rng = random.Random(seed)
    ids = overlap.tolist()
    rng.shuffle(ids)
    cold_groups = (ids[9 * step :], ids[8 * step : 9 * step])
    splits = []
    for rows, cold in zip(domains, cold_groups):
        held = np.isin(rows[:, 0], cold)
        train, holdout = rows[~held], rows[held]
        test = np.fromiter((rng.randint(0, 1) for _ in holdout), dtype=bool, count=len(holdout))
        if not test.any() or test.all():
            raise ValueError("Empty validation or test split; choose another seed")
        splits.append((train, holdout[~test], holdout[test]))
    for i, (train, valid, test) in enumerate(splits):
        cold = np.union1d(valid[:, 0], test[:, 0])
        if (
            np.intersect1d(train[:, 0], cold).size
            or not np.isin(cold, splits[1 - i][0][:, 0]).all()
        ):
            raise RuntimeError("Invalid cold-start partition")
        if len(train) + len(valid) + len(test) != len(domains[i]):
            raise RuntimeError("Incomplete interaction partition")
    return splits, len(overlap)


def prepare(pair, paths, output, seed):
    reverse = "_".join(reversed(pair.split("_")))
    destinations = (output / pair, output / reverse)
    if any(p.exists() for p in destinations):
        raise FileExistsError(
            f"Output for {pair} or {reverse} already exists; choose a fresh --output"
        )
    users, items = {}, {}
    inputs = [read_ratings(p, users, items) for p in paths]
    rows, counts = zip(*inputs)
    unique = [len(a) for a in rows]
    user_count, item_count = len(users), len(items)
    del inputs, users, items
    domains, n_users, sizes = filter_pair(rows, user_count, item_count)
    del rows
    splits, overlap = split_pair(domains, seed)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix=".building-") as temp:
        for i, dest in enumerate(destinations):
            folder = Path(temp) / dest.name
            folder.mkdir()
            source = splits[i][0]
            target, valid, test = splits[1 - i]
            for name, values in (
                ("source_train", source),
                ("target_train", target),
                ("target_valid", valid),
                ("target_test", test),
            ):
                np.savetxt(folder / (name + ".txt"), values, fmt="%d", delimiter="\t")
            meta = dict(
                protocol="amazon2014_rebuilt_v1",
                direction=dest.name,
                seed=seed,
                source_file=paths[i].name,
                target_file=paths[1 - i].name,
                source_raw_rows=counts[i],
                target_raw_rows=counts[1 - i],
                source_unique_rows=unique[i],
                target_unique_rows=unique[1 - i],
                n_users=n_users,
                n_source_items=sizes[i],
                n_target_items=sizes[1 - i],
                n_shared_total=overlap,
                n_shared=8 * (overlap // 10),
                n_cold_users=len(np.union1d(valid[:, 0], test[:, 0])),
                n_source_train_rows=len(source),
                n_target_train_rows=len(target),
                n_target_valid_rows=len(valid),
                n_target_test_rows=len(test),
            )
            (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        for dest in destinations:
            (Path(temp) / dest.name).rename(dest)
    print(f"Created {pair} and {reverse}: {overlap:,} shared users before holdout", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Build bidirectional IEA-CDR splits from Amazon 2014 ratings"
    )
    parser.add_argument(
        "--raw",
        type=Path,
        required=True,
        help="Folder containing ratings_*.csv or ratings_*.csv.gz",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Destination for the direction folders"
    )
    parser.add_argument(
        "--pairs", nargs="+", choices=PAIRS, help="Default: process all available new pairs"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.raw.is_dir():
        parser.error(f"Missing input directory: {args.raw}")
    if args.output.resolve() == args.raw.resolve():
        parser.error("Use a separate output directory")
    pending = {}
    for pair in dict.fromkeys(args.pairs or PAIRS):
        a, b = pair.split("_")
        paths = [locate(args.raw, d) for d in (a, b)]
        if None in paths:
            missing = [f"ratings_{CATEGORIES[d]}.csv" for d, p in zip((a, b), paths) if p is None]
            message = f"{pair}: missing or still downloading: {', '.join(missing)}"
            if args.pairs:
                parser.error(message)
            print("Skipping", message)
            continue
        dest = [args.output / pair, args.output / f"{b}_{a}"]
        if not args.pairs and all((p / "meta.json").is_file() for p in dest):
            print(f"Skipping existing pair {pair}; use a fresh --output to rebuild")
            continue
        if any(p.exists() for p in dest):
            parser.error(f"Output exists for {pair} or {b}_{a}; choose a fresh --output")
        pending[pair] = paths
    if not pending:
        print("No new complete pairs to process.")
        return
    for pair, paths in pending.items():
        prepare(pair, paths, args.output, args.seed)


if __name__ == "__main__":
    main()
