"""Command-line interface.

    perceptra-train run pipeline.yaml [--set output.task=detect] [--shard 0/4] [--limit 50]
    perceptra-train validate pipeline.yaml [--load-models]
    perceptra-train inspect model.pt [model2.pt ...]
    perceptra-train finalize runs/my_dataset
    perceptra-train convert --images ... --annotations ... --output ...   (legacy box -> mask)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Any

import yaml

from perceptra_train.__version__ import __version__


def _overrides(args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in args.set or []:
        if "=" not in item:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        k, v = item.split("=", 1)
        out[k] = yaml.safe_load(v)
    if getattr(args, "shard", None):
        out["runtime.shard"] = args.shard
    if getattr(args, "limit", None) is not None:
        out["runtime.limit"] = args.limit
    if getattr(args, "device", None):
        out["runtime.device"] = args.device
    if getattr(args, "no_resume", False):
        out["runtime.resume"] = False
    if getattr(args, "output", None):
        out["output.dir"] = args.output
    return out


def cmd_run(args: argparse.Namespace) -> int:
    from perceptra_train.pipeline import run_pipeline

    stats = run_pipeline(args.config, **_overrides(args))
    if args.json:
        print(json.dumps(stats, indent=2))
    return 0 if stats["images"]["errors"] == 0 else 2


def cmd_validate(args: argparse.Namespace) -> int:
    from perceptra_train.pipeline import PipelineConfig, build_pipeline

    cfg = PipelineConfig.from_yaml(args.config, _overrides(args))
    print(f"config OK (fingerprint {cfg.fingerprint()})")
    if args.load_models:
        p = build_pipeline(cfg)
        try:
            print(f"categories: {p.categories}")
            for prod in p.producers:
                print(f"producer {prod.name}: task={prod.task} map={prod.class_map}")
            for f in p.image_filters + p.instance_filters:
                print(f"filter {f.name}: {type(f).__name__} image_level={f.image_level}")
            print(f"images: {sum(1 for _ in p.source)}")
        finally:
            p.close()
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    from perceptra_train.models.ultralytics import inspect_model

    for w in args.weights:
        print(json.dumps(inspect_model(w), indent=2))
    return 0


def cmd_finalize(args: argparse.Namespace) -> int:
    from perceptra_train.pipeline import finalize

    finalize(args.out_dir)
    return 0


def cmd_convert(args: argparse.Namespace) -> int:
    from perceptra_train import DataGenerator

    with DataGenerator(
        segmentor_config={
            "model": args.model,
            "device": args.device,
            "backend": "torch",
            "precision": "fp16" if args.device == "cuda" else "fp32",
        },
        min_score_threshold=args.min_score,
        min_area=args.min_area,
    ) as generator:
        generator.process_dataset(
            images_dir=args.images,
            annotations_path=args.annotations,
            output_dir=args.output,
            input_format=args.input_format,
            output_format=args.output_format,
            save_visualizations=not args.no_vis,
        )
    return 0


def _add_convert_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--images", required=True, help="Directory containing images")
    p.add_argument("--annotations", required=True, help="COCO json or YOLO labels dir")
    p.add_argument("--output", required=True, help="Output directory")
    p.add_argument("--input-format", choices=["yolo", "coco"], default="coco")
    p.add_argument("--output-format", choices=["yolo", "coco", "masks"], default="coco")
    p.add_argument("--model", default="sam_v1", help="SAM model (sam_v1 or sam_v2)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--min-score", type=float, default=0.5)
    p.add_argument("--min-area", type=int, default=100)
    p.add_argument("--no-vis", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="perceptra-train",
        description="Generate training data from combinations of models (producers + filters).",
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("config", help="pipeline YAML")
        p.add_argument("--set", action="append", metavar="KEY=VALUE",
                       help="override a config value, e.g. --set output.task=detect")

    p = sub.add_parser("run", help="run a pipeline")
    common(p)
    p.add_argument("--shard", help="process shard i of N, e.g. 0/4")
    p.add_argument("--limit", type=int, help="process at most N images")
    p.add_argument("--device", help="override runtime.device (cpu, 0, cuda:1, ...)")
    p.add_argument("--output", help="override output.dir")
    p.add_argument("--no-resume", action="store_true", help="reprocess images already done")
    p.add_argument("--json", action="store_true", help="print stats as JSON")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("validate", help="validate a pipeline config")
    common(p)
    p.add_argument("--load-models", action="store_true", help="also load models and check classes")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("inspect", help="print task and class names of model weights")
    p.add_argument("weights", nargs="+")
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("finalize", help="merge shard outputs and write stats.json")
    p.add_argument("out_dir")
    p.set_defaults(func=cmd_finalize)

    p = sub.add_parser("convert", help="legacy: detection boxes -> SAM masks")
    _add_convert_args(p)
    p.set_defaults(func=cmd_convert)
    return parser


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    # legacy invocation: `perceptra-train --images ... --annotations ...`
    if argv and argv[0].startswith("--") and argv[0] not in ("--help", "--version", "--verbose"):
        argv = ["convert", *argv]
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        sys.exit(args.func(args))
    except (ValueError, FileNotFoundError, RuntimeError, KeyError) as e:
        if args.verbose:
            raise
        logging.getLogger("perceptra_train").error("%s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
