"""Step 1 (Recommendation): download and verify processed datasets and embeddings."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

HF_DATA_REPO = "junchenfu/diger-processed-data"

DATASET_SPECS = {
    "beauty": {
        "embedding": "Beauty.emb-llama.npy",
        "shape": (12101, 4096),
        "map_items": 12102,
        "splits": {"train": 131413, "valid": 22363, "test": 22363},
        "sha256": {
            "beauty.train.jsonl": "e5b1d7ceb62d5294f4786b711dba829c844488a7bd229aca65e4905e4b85962d",
            "beauty.valid.jsonl": "04c38f3a5c81a8b9f3010fa0676599ab3d718c3d40b6edbfafd910c20578089d",
            "beauty.test.jsonl": "88d594ff285b58854d5445b6d8ed08934b6c4b2a5e6d1bbbd4ca04ad07775ba5",
            "beauty.emb_map.json": "393505f65b7ebd13b3e54d80827bac7bc3cc592cfa113321f2a715287815a97e",
            "Beauty.emb-llama.npy": "08b80b2be6d12438d4da6001fab566b015ba209ac2ad9c4690628f4be24fe16a",
        },
    },
    "instruments": {
        "embedding": "Instruments.emb-llama.npy",
        "shape": (9922, 4096),
        "map_items": 9923,
        "splits": {"train": 131837, "valid": 24772, "test": 24772},
        "sha256": {
            "instruments.train.jsonl": "5bda67dd8dec784f2319241e180496ad5140e5fc5287354491bc234a5a5b1153",
            "instruments.valid.jsonl": "8d2528754459c2bc3e47f3e2360fe8aa8a756a76c9b2a737b89093218a8bd67b",
            "instruments.test.jsonl": "c7b31f37a73a7f80d2f753e8861635af8fc4242e8f302afedfe82f4c8f3bb2a0",
            "instruments.emb_map.json": "4d8259da2d217407f719f9ae466063ebf082d5580bcf28ac46b970e1733c01b4",
            "Instruments.emb-llama.npy": "ee51e5e41451743c83154c7ea6bd673534b2f9f8318bad28a533604f0fafbe14",
        },
    },
    "yelp": {
        "embedding": "Yelp.emb-llama.npy",
        "shape": (20033, 4096),
        "map_items": 20034,
        "splits": {"train": 225061, "valid": 30431, "test": 30431},
        "sha256": {
            "yelp.train.jsonl": "5a90029c196fd5ad216056bbf4987225973f0fde75ee2a0d33a22735c732da10",
            "yelp.valid.jsonl": "a06ecba37f8f4d1ab226018dad40d2cceb77e9527f5206d2a57f369cc8149083",
            "yelp.test.jsonl": "675e979463f3290209731e0d7fc08b4e5f6ba97d7b77d39c9b3b6c71e5952dd4",
            "yelp.emb_map.json": "5fc71078cc21398113c3ea391a0948e7323ba97a7a5611eca54bd80d56ac1858",
            "Yelp.emb-llama.npy": "7e313fc32174f91db96da9cef3859012af5e3db46d963f36da7823ba622cf484",
        },
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_lfs_pointer(path: Path) -> bool:
    with path.open("rb") as handle:
        return handle.read(64).startswith(b"version https://git-lfs.github.com/spec/v1")


def _count_lines(path: Path) -> int:
    with path.open("rb") as handle:
        return sum(1 for _ in handle)


def verify_dataset(data_root: Path, dataset: str, check_sha256: bool = True) -> dict:
    spec = DATASET_SPECS[dataset]
    ds_dir = data_root / dataset
    if not ds_dir.is_dir():
        raise FileNotFoundError(f"Missing dataset directory: {ds_dir}")

    map_path = ds_dir / f"{dataset}.emb_map.json"
    emb_path = ds_dir / spec["embedding"]
    required = [
        map_path,
        emb_path,
        *(ds_dir / f"{dataset}.{split}.jsonl" for split in ("train", "valid", "test")),
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Missing required file: {path}")
        if _is_lfs_pointer(path):
            raise ValueError(f"Git-LFS pointer not downloaded: {path}")

    mapping = json.loads(map_path.read_text(encoding="utf-8"))
    if len(mapping) != spec["map_items"]:
        raise ValueError(f"{dataset}: mapping has {len(mapping)} entries, expected {spec['map_items']}")
    if mapping.get("[PAD]") != 0:
        raise ValueError(f"{dataset}: mapping must reserve 0 for [PAD]")

    emb = np.load(emb_path, mmap_mode="r")
    if tuple(emb.shape) != spec["shape"]:
        raise ValueError(f"{dataset}: embedding shape {tuple(emb.shape)}, expected {spec['shape']}")

    split_counts = {}
    for split, expected in spec["splits"].items():
        actual = _count_lines(ds_dir / f"{dataset}.{split}.jsonl")
        if actual != expected:
            raise ValueError(f"{dataset}.{split}: {actual} rows, expected {expected}")
        split_counts[split] = actual

    if check_sha256:
        for fname, expected_digest in spec["sha256"].items():
            actual_digest = sha256_file(ds_dir / fname)
            if actual_digest != expected_digest:
                raise ValueError(
                    f"{dataset}/{fname}: SHA-256 mismatch ({actual_digest} != {expected_digest})"
                )

    return {
        "dataset": dataset,
        "dir": str(ds_dir),
        "items": spec["shape"][0],
        "embedding_shape": list(spec["shape"]),
        "splits": split_counts,
        "sha256_verified": check_sha256,
    }


def _copy_local_dataset(src_root: Path, dst_root: Path, dataset: str) -> None:
    src_dir = src_root / dataset
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Local source missing {src_dir}")
    dst_dir = dst_root / dataset
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.is_file():
            target = dst_dir / item.name
            if not target.exists():
                shutil.copyfile(item, target)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset",
        choices=["beauty", "instruments", "yelp", "all"],
        default="all",
        help="Dataset(s) to download and verify.",
    )
    p.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/rec"),
        help="Target root directory (files placed under <data-root>/<dataset>/).",
    )
    p.add_argument(
        "--local-dir",
        type=Path,
        default=None,
        help="Optional local directory containing already-downloaded <dataset>/ subdirectories.",
    )
    p.add_argument(
        "--repo-id",
        type=str,
        default=HF_DATA_REPO,
        help="Hugging Face dataset repo containing processed recommendation splits and embeddings.",
    )
    p.add_argument(
        "--skip-sha256",
        action="store_true",
        help="Skip SHA-256 verification (still validates shapes and row counts).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    datasets = ["beauty", "instruments", "yelp"] if args.dataset == "all" else [args.dataset]
    data_root = args.data_root
    data_root.mkdir(parents=True, exist_ok=True)

    if args.local_dir is not None:
        src = args.local_dir.resolve()
        dst = data_root.resolve()
        if src != dst:
            for ds in datasets:
                _copy_local_dataset(src, dst, ds)
    else:
        missing = [
            ds
            for ds in datasets
            if not (data_root / ds / DATASET_SPECS[ds]["embedding"]).is_file()
        ]
        if missing:
            from huggingface_hub import snapshot_download

            patterns = [f"{ds}/*" for ds in missing]
            print(
                f"Downloading {missing} from Hugging Face dataset {args.repo_id} -> {data_root} ...",
                flush=True,
            )
            snapshot_download(
                repo_id=args.repo_id,
                repo_type="dataset",
                allow_patterns=patterns,
                local_dir=str(data_root),
            )

    reports = []
    for ds in datasets:
        report = verify_dataset(data_root, ds, check_sha256=not args.skip_sha256)
        reports.append(report)
        print("REC_DATA_VERIFIED=" + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
