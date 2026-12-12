<div align="center">

<img src="assets/logo.svg" width="104" alt="CVlytics logo">

<h1>CVlytics</h1>

<p>
  <strong>MIT-licensed object detection in PyTorch</strong><br>
  ONNX Runtime and OpenVINO export for CPU and Intel iGPU inference
</p>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green?style=plastic" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.10%2B-3776AB?style=plastic&logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=plastic&logo=pytorch&logoColor=white" alt="PyTorch 2.2+"></a>
  <a href="https://onnxruntime.ai/"><img src="https://img.shields.io/badge/ONNX_Runtime-supported-005CED?style=plastic&logo=onnx&logoColor=white" alt="ONNX Runtime"></a>
  <a href="https://docs.openvino.ai/"><img src="https://img.shields.io/badge/OpenVINO-supported-0071C5?style=plastic&logo=intel&logoColor=white" alt="OpenVINO"></a>
</p>

<p>
  <a href="https://github.com/Arglax/CVlytics/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/Arglax/CVlytics/ci.yml?branch=main&style=plastic&label=tests" alt="Tests"></a>
  <a href="https://colab.research.google.com/github/Arglax/CVlytics/blob/main/notebooks/train_colab.ipynb"><img src="https://img.shields.io/badge/Colab-open_notebook-F9AB00?style=plastic&logo=googlecolab&logoColor=white" alt="Open in Colab"></a>
  <a href="#roadmap"><img src="https://img.shields.io/badge/status-under_development-orange?style=plastic" alt="Status: under development"></a>
  <a href="https://github.com/Arglax/CVlytics/stargazers"><img src="https://img.shields.io/github/stars/Arglax/CVlytics?style=plastic" alt="GitHub stars"></a>
  <a href="https://github.com/Arglax/CVlytics/commits/main"><img src="https://img.shields.io/github/last-commit/Arglax/CVlytics?style=plastic" alt="Last commit"></a>
</p>

<p>
  <a href="#installation">Installation</a> &nbsp;|&nbsp;
  <a href="#python-api">Python API</a> &nbsp;|&nbsp;
  <a href="#cli">CLI</a> &nbsp;|&nbsp;
  <a href="#benchmarks-pascal-voc-20072012">Benchmarks</a> &nbsp;|&nbsp;
  <a href="#training-on-google-colab">Colab</a> &nbsp;|&nbsp;
  <a href="#dataset-format">Dataset format</a> &nbsp;|&nbsp;
  <a href="#exported-models">Export</a> &nbsp;|&nbsp;
  <a href="#roadmap">Roadmap</a>
</p>

</div>

---

> [!NOTE]
> **Under development.** The API may change between versions, and no pretrained weights are published yet.

CVlytics has no AGPL dependencies (everything it installs is MIT, BSD or Apache-2.0) and collects no telemetry. Configuration is passed as typed objects, so there is no global state and no implicit YAML merging. The `datasets`, `models`, `engine` and `export` packages do not depend on the top-level API and can be used separately.

## Installation

Requires Python 3.10 or newer.

```bash
git clone https://github.com/Arglax/CVlytics.git
cd CVlytics
pip install -e .
```

Optional extras:

```bash
pip install -e ".[export]"   # onnx, onnxruntime, openvino
pip install -e ".[dev]"      # pytest, ruff
```

For a CPU-only install, get the CPU build of PyTorch first:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

## Python API

```python
from cvlytics import DataConfig, ExportConfig, Model, TrainConfig

data = DataConfig.from_file("data.yaml")
model = Model.from_preset("nano", names=data.names)  # nano, small, medium, large

model.train(data, TrainConfig(epochs=50, out_dir="runs/exp1"))
metrics = model.val(data)                            # {"map50_95": ..., "map50": ...}

for det in model.predict("image.jpg"):
    print(det.boxes, det.scores, det.class_names())  # xyxy, original image pixels

model.export(ExportConfig(format="onnx"), "runs/exp1/model.onnx")
model.export(ExportConfig(format="openvino"), "runs/exp1/model.xml")

model = Model.load("runs/exp1/best.pt")
```

`Model.train` writes `last.pt`, `best.pt` and `results.csv` to `TrainConfig.out_dir`. Mixed precision is used on CUDA and disabled on CPU.

Key `TrainConfig` and `DataConfig` knobs:

- `use_ema` (default `True`, alias `ema`) and `ema_decay` (default `0.9999`): maintain an exponential moving average of model weights with decay warmup; used for validation, `best.pt`, and `last.pt`.
- `box_loss_weight` (default `7.5`) and `cls_loss_weight` (default `0.5`): balance CIoU box regression against BCE classification loss.
- `close_mosaic_epochs` (default `10`): disables `DataConfig.mosaic` (default `1.0`) and `DataConfig.mixup` (default `0.0`) during the final epochs so box geometry sharpens on clean images.
- `model.val(data, per_class=True)` returns `ap50/<k>` and `ap50_95/<k>` per class (format with `cvlytics.engine.per_class_table(metrics, model.names)`).

An interrupted run continues from its `last.pt`, which stores the optimizer, scheduler and EMA state:

```python
model = Model.load("runs/exp1/last.pt")
model.train(data, TrainConfig(epochs=50, out_dir="runs/exp1", resume="runs/exp1/last.pt"))
```

## Training on Google Colab

[`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) installs CVlytics from GitHub on a GPU runtime, runs a convergence check on synthetic data, trains on a COCO val2017 subset, and exports the result. [Open it in Colab](https://colab.research.google.com/github/Arglax/CVlytics/blob/main/notebooks/train_colab.ipynb).

[`notebooks/train_voc.ipynb`](notebooks/train_voc.ipynb) trains on Pascal VOC 2007+2012 trainval and evaluates on the VOC 2007 test set. [Open it in Colab](https://colab.research.google.com/github/Arglax/CVlytics/blob/main/notebooks/train_voc.ipynb).

[`notebooks/train_coco.ipynb`](notebooks/train_coco.ipynb) pretrains `small` on full COCO 2017 (118k train / 5k val, 80 classes) with Google Drive checkpointing and resume support. [Open it in Colab](https://colab.research.google.com/github/Arglax/CVlytics/blob/main/notebooks/train_coco.ipynb).

[`notebooks/train_coco_g4.ipynb`](notebooks/train_coco_g4.ipynb) pretrains `medium` on full COCO 2017 for 300 epochs, tuned for high-VRAM G4 GPUs (TF32, cuDNN benchmark, batch 128). [Open it in Colab](https://colab.research.google.com/github/Arglax/CVlytics/blob/main/notebooks/train_coco_g4.ipynb).

## CLI

```bash
cvlytics check   --data data.yaml
cvlytics train   --data data.yaml --model nano --epochs 50 --out runs/exp1
cvlytics train   --data data.yaml --epochs 50 --out runs/exp1 --resume runs/exp1/last.pt
cvlytics val       --data data.yaml --weights runs/exp1/best.pt --per-class
cvlytics predict   --weights runs/exp1/best.pt --source image.jpg
cvlytics export    --weights runs/exp1/best.pt --format openvino --img-size 640
cvlytics benchmark --weights runs/exp1/best.pt --source dataset/images/val --img-size 640
```

`cvlytics <command> --help` lists the options of each command.

## Benchmarks (Pascal VOC 2007+2012)

Trained from scratch on Pascal VOC 2007+2012 `trainval` (16,551 images, 20 classes) and evaluated on VOC 2007 `test` (4,952 images, non-difficult objects) using the COCO-style evaluator (`pycocotools`).

| Version | Preset | Params | Input | Epochs | Hardware | mAP50 | mAP50-95 | Export |
|:---|:---|---:|---:|---:|:---|---:|---:|:---|
| v0.1.0 | `small` | 9.88M | 640px | 80 (from scratch) | Tesla T4 (FP16 AMP, batch 32) | 73.25% | 45.56% | ONNX & OpenVINO verified |
| v0.2.0 | `small` | 9.88M | 640px | 80 (from scratch) | A100 80GB (FP16 AMP, batch 96) | 70.89% | 45.62% | ONNX & OpenVINO verified |

CPU inference parity and single-image latency for `small` (640px, 16 VOC test images, 50 timed runs on Colab CPU):

| Runtime | ms/img | FPS | Max box delta | Max score delta |
|:---|---:|---:|---:|---:|
| PyTorch | 73.09 | 13.7 | 0 | 0 |
| ONNX Runtime | 51.66 | 19.4 | 4.88e-4 | 5.75e-6 |
| OpenVINO | 57.27 | 17.5 | 7.32e-4 | 3.25e-6 |

Note on v0.2.0: Mosaic (`1.0`) + `close_mosaic_epochs=10` lifted `mAP50-95` by +0.1046 in the final 10 epochs and cut the train/val loss gap from +0.724 to +0.234; because batch 96 has 3x fewer optimizer steps per epoch than batch 32, longer schedules (e.g. 150 epochs) give Mosaic time to fully converge.

Reproduce or run the v0.2.0 training recipe with [`notebooks/train_voc.ipynb`](notebooks/train_voc.ipynb).

## Dataset format

The loader reads the YOLO layout: one text file per image, one `class cx cy w h` row per object, coordinates normalized to [0, 1].

```
dataset/
  images/train/0001.jpg
  images/val/0002.jpg
  labels/train/0001.txt
  labels/val/0002.txt
```

```yaml
# data.yaml
path: dataset
train: images/train
val: images/val
names:
  0: person
  1: car
```

`DataConfig.from_file` accepts this YAML or the equivalent JSON. COCO JSON annotations are read with `DataConfig(format="coco", train_annotations=..., val_annotations=...)`.

`cvlytics check` (or `cvlytics.datasets.check_dataset`) reports the following and exits non-zero if any error is found:

| Severity | Checks |
|:---:|:---|
| error | unreadable image, malformed row, class ID out of range, coordinates outside [0, 1], zero-area box |
| warning | box extending past the image edge, duplicate rows, image without a label file, label file without an image |

## Exported models

| | Name | Shape | Contents |
|:---|:---|:---|:---|
| input | `images` | `(batch, 3, size, size)` | RGB, float32, [0, 1], letterboxed |
| output | `predictions` | `(batch, anchors, 4 + num_classes)` | xyxy boxes in input pixels, then class probabilities |

NMS is not part of the graph. ONNX export checks the output against PyTorch with ONNX Runtime unless `ExportConfig(verify=False)` is set.

```python
import torch
from cvlytics.export import OpenVINORunner
from cvlytics.models import postprocess

runner = OpenVINORunner("runs/exp1/model.xml", device="GPU")  # "CPU", "GPU" or "AUTO"
detections = postprocess(torch.from_numpy(runner(batch)))
```

`OnnxRunner` has the same interface.

To verify numerical parity and measure CPU latency across PyTorch, ONNX Runtime and OpenVINO:

```python
from cvlytics import Model
from cvlytics.export import parity_table, verify_export_parity

model = Model.load("runs/exp1/best.pt")
results = verify_export_parity(
    model.detector,
    onnx_path="runs/exp1/model.onnx",
    openvino_path="runs/exp1/model.xml",
    runs=50,
)
print(parity_table(results))
```

## Package layout

| Package | Contents |
|:---|:---|
| `cvlytics.config` | `DataConfig`, `ModelConfig`, `TrainConfig`, `LossConfig`, `PredictConfig`, `ExportConfig` |
| `cvlytics.datasets` | YOLO and COCO loaders, augmentations (mosaic, mixup, scale, translate, flip, HSV), dataset check |
| `cvlytics.models` | Backbone, neck, head, loss, NMS |
| `cvlytics.engine` | Trainer, validator, COCO mAP evaluator, checkpoints |
| `cvlytics.export` | ONNX and OpenVINO export, runtime runners |

## Reference model

An anchor-free single-stage detector:

- CSP backbone with outputs at strides 8, 16 and 32
- PAN neck
- Decoupled head predicting class logits and left, top, right, bottom distances per grid cell
- Task-aligned label assignment (TOOD), CIoU box loss, BCE classification loss

| Preset | Width | Depth |
|:---|:---:|:---:|
| `nano` | 0.25 | 0.34 |
| `small` | 0.50 | 0.34 |
| `medium` | 0.75 | 0.67 |
| `large` | 1.00 | 1.00 |

## Tests

```bash
pytest
```

The suite runs on CPU. It generates a synthetic dataset at 128x128 and covers the data pipeline, model, loss, a training and validation step, resuming, the Python API, the CLI, and ONNX and OpenVINO export.

```bash
pytest -m slow
```

The slow test trains `nano` on the synthetic dataset for 40 epochs and requires mAP50 above 0.6 on held-out images. It takes a few minutes on CPU.

## Roadmap

- COCO benchmarks on Google Colab T4 and A100 GPUs
- Pretrained weights
- RT-DETR style detector behind the same `Model` API
- INT8 post-training quantization for OpenVINO
- Multi-GPU training

## License

MIT. See [LICENSE](LICENSE).
