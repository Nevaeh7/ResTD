"""Step 3: single-stage ResTD generative retrieval training and evaluation."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .train_calir_opt import main as train_gr_main


def _run_bundle_eval(argv: list[str]) -> bool:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--bundle", default=None)
    pre.add_argument("--locale", choices=["us", "es", "jp"], default=None)
    pre.add_argument("--data-root", default="data")
    pre.add_argument("--output-root", default="outputs")
    pre.add_argument("--device", default="cuda:0")
    pre.add_argument("--eval-queries", type=int, default=0)
    args, _ = pre.parse_known_args(argv)
    if not args.bundle:
        return False
    if not args.locale:
        raise SystemExit("--locale is required with --bundle")
    from .bundle import verify
    from .data import Catalog
    from .evaluate import evaluate

    bundle, manifest = verify(args.bundle, args.locale, "checkpoint/")
    catalog = Catalog(Path(args.data_root) / f"esci_{args.locale}")
    if catalog.contract() != manifest["catalog"]:
        raise ValueError("Run bundle preparation and tokenization before GR")
    ev = manifest["evaluation"]
    evaluate(
        bundle / "checkpoint",
        catalog,
        Path(args.output_root) / args.locale / "metrics.json",
        device=args.device,
        num_beams=ev["num_beams"],
        category_width=ev["category_width"],
        limit=args.eval_queries,
        expected_queries=ev["expected_queries"],
        constraint_weight=ev["constraint_weight"],
        decoding=ev["decoding"],
        relevance=ev["relevance"],
    )
    return True


def main(argv: list[str] | None = None) -> None:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if _run_bundle_eval(args_list):
        return
    train_gr_main(args_list)


if __name__ == "__main__":
    main()
