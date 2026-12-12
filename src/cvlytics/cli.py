"""Command line interface."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cvlytics.config import MODEL_PRESETS, DataConfig, ExportConfig, PredictConfig, TrainConfig


def _data_config(args: argparse.Namespace) -> DataConfig:
    overrides = {
        key: value
        for key in ("img_size", "batch_size", "workers")
        if (value := getattr(args, key, None)) is not None
    }
    return DataConfig.from_file(args.data, **overrides)


def _cmd_check(args: argparse.Namespace) -> int:
    from cvlytics.datasets import check_dataset

    data = _data_config(args)
    ok = True
    for split in ("train", "val"):
        report = check_dataset(data, split)
        print(report.summary(data.names, max_issues=args.max_issues))
        ok &= report.ok
    print("dataset OK" if ok else "dataset has errors")
    return 0 if ok else 1


def _cmd_train(args: argparse.Namespace) -> int:
    from cvlytics.api import Model

    data = _data_config(args)
    if args.resume:
        model = Model.load(args.resume)
    elif args.weights:
        model = Model.from_pretrained(args.weights, data.names)
    else:
        model = Model.from_preset(args.model, data.names)
    cfg = TrainConfig(
        resume=args.resume,
        epochs=args.epochs, device=args.device, lr=args.lr, optimizer=args.optimizer,
        amp=not args.no_amp, seed=args.seed, out_dir=args.out,
        use_ema=not args.no_ema, close_mosaic_epochs=args.close_mosaic,
        box_loss_weight=args.box_weight, cls_loss_weight=args.cls_weight,
    )
    model.train(data, cfg)
    print(f"weights saved to {Path(args.out) / 'best.pt'}")
    return 0


def _cmd_val(args: argparse.Namespace) -> int:
    from cvlytics.api import Model

    model = Model.load(args.weights)
    data = _data_config(args)
    metrics = model.val(data, device=args.device, per_class=args.per_class)
    if args.per_class:
        from cvlytics.engine import per_class_table

        print(per_class_table(metrics, model.names))
    print(f"mAP50-95 {metrics['map50_95']:.4f}  mAP50 {metrics['map50']:.4f}")
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    from cvlytics.api import Model
    from cvlytics.datasets.yolo import IMAGE_EXTENSIONS
    from cvlytics.export.parity import (
        load_batch,
        parity_table,
        random_batch,
        verify_export_parity,
    )

    images = random_batch(args.num_images, args.img_size)
    if args.source:
        source = Path(args.source)
        paths = (
            sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
            if source.is_dir()
            else [source]
        )[: args.num_images]
        images = load_batch(paths, args.img_size)
    results = verify_export_parity(
        Model.load(args.weights).detector, images, onnx_path=args.onnx,
        openvino_path=args.openvino, runtimes=args.runtimes, runs=args.runs,
    )
    print(parity_table(results))
    worst = max(row["max_score_delta"] for row in results.values())
    return 0 if worst <= args.score_tol else 1


def _cmd_predict(args: argparse.Namespace) -> int:
    from cvlytics.api import Model
    from cvlytics.datasets.yolo import IMAGE_EXTENSIONS

    source = Path(args.source)
    paths = (
        sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        if source.is_dir()
        else [source]
    )
    model = Model.load(args.weights)
    cfg = PredictConfig(conf_threshold=args.conf, iou_threshold=args.iou)
    for path in paths:
        result = model.predict(path, img_size=args.img_size, cfg=cfg, device=args.device)[0]
        print(f"{path}: {len(result)} detections")
        for box, score, name in zip(result.boxes, result.scores, result.class_names()):
            x1, y1, x2, y2 = box.tolist()
            print(f"  {name} {score:.3f} [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    from cvlytics.api import Model

    cfg = ExportConfig(
        format=args.format, img_size=args.img_size, batch_size=args.batch_size,
        dynamic_batch=args.dynamic_batch, opset=args.opset, openvino_fp16=args.fp16,
    )
    out = args.out or Path(args.weights).with_suffix(".onnx")
    print(f"exported {Model.load(args.weights).export(cfg, out)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cvlytics", description="CVlytics object detection")
    commands = parser.add_subparsers(dest="command", required=True)

    def add_data(p: argparse.ArgumentParser) -> None:
        p.add_argument("--data", required=True, help="dataset config (YAML or JSON)")
        p.add_argument("--img-size", type=int, default=None)
        p.add_argument("--batch-size", type=int, default=None)
        p.add_argument("--workers", type=int, default=None)

    p = commands.add_parser("check", help="verify dataset labels and images")
    add_data(p)
    p.add_argument("--max-issues", type=int, default=20)
    p.set_defaults(func=_cmd_check)

    p = commands.add_parser("train", help="train a model")
    add_data(p)
    p.add_argument("--model", default="nano", choices=sorted(MODEL_PRESETS))
    p.add_argument("--weights", default=None, help="start from a checkpoint instead of a preset")
    p.add_argument("--resume", default=None, help="continue a run from its last.pt")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--optimizer", default="sgd", choices=["sgd", "adamw"])
    p.add_argument("--device", default="auto")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-ema", action="store_true", help="validate and save the raw weights")
    p.add_argument("--close-mosaic", type=int, default=10,
                   help="final epochs trained without mosaic and mixup")
    p.add_argument("--box-weight", type=float, default=7.5)
    p.add_argument("--cls-weight", type=float, default=0.5)
    p.add_argument("--out", default="runs/train")
    p.set_defaults(func=_cmd_train)

    p = commands.add_parser("val", help="compute COCO mAP on the validation split")
    add_data(p)
    p.add_argument("--weights", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--per-class", action="store_true", help="print AP50 and AP50-95 per class")
    p.set_defaults(func=_cmd_val)

    p = commands.add_parser(
        "benchmark", help="compare PyTorch, ONNX Runtime and OpenVINO outputs and CPU latency"
    )
    p.add_argument("--weights", required=True)
    p.add_argument("--source", default=None, help="image or folder; random input if omitted")
    p.add_argument("--num-images", type=int, default=8)
    p.add_argument("--img-size", type=int, default=640)
    p.add_argument("--runtimes", nargs="+", default=["onnx", "openvino"],
                   choices=["onnx", "openvino"])
    p.add_argument("--onnx", default=None, help="existing .onnx file (exported if omitted)")
    p.add_argument("--openvino", default=None, help="existing .xml file (exported if omitted)")
    p.add_argument("--runs", type=int, default=50, help="timed single-image runs per runtime")
    p.add_argument("--score-tol", type=float, default=1e-2,
                   help="exit with status 1 if any score differs by more than this")
    p.set_defaults(func=_cmd_benchmark)

    p = commands.add_parser("predict", help="run detection on an image or a folder")
    p.add_argument("--weights", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--img-size", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.6)
    p.add_argument("--device", default="auto")
    p.set_defaults(func=_cmd_predict)

    p = commands.add_parser("export", help="export to ONNX or OpenVINO")
    p.add_argument("--weights", required=True)
    p.add_argument("--format", default="onnx", choices=["onnx", "openvino"])
    p.add_argument("--img-size", type=int, default=640)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--dynamic-batch", action="store_true")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--fp16", action="store_true", help="compress OpenVINO weights to FP16")
    p.add_argument("--out", default=None)
    p.set_defaults(func=_cmd_export)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
