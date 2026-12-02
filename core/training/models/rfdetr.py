"""RF-DETR (Roboflow; Apache 2.0 for sizes nano to large, XL and 2XL are under a paid licence).

Training settings and the export follow All-Deep OD/od_train.py and OD/export_onnx.py, which made the
deployed rfdetr_nano_1. Only what is RF-DETR's own lives here; the deployed models' ONNX interface is core/training/interface.py.
"""
import contextlib
import json
import sys
import types
from copy import deepcopy
from pathlib import Path

from core.dataprep import store
from core.dataprep.formats import coco

# RF-DETR reads a Roboflow-style COCO export: these split folder names and json file name, a dummy
# category 0 in front of the real ones, and a test/ split that must exist.
SPLIT_DIRS = {"train": "train", "val": "valid", "test": "test"}
ANNOTATIONS = "_annotations.coco.json"
DUMMY_CATEGORY = {"id": 0, "name": "objects", "supercategory": "none"}
CLASS_INDEX = 1  # logit of store class 0, after the dummy category
TRAIN_LOG = "train.log"  # rfdetr's per-batch output, in the model folder; the console gets one line per epoch

SIZES = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium", "large": "RFDETRLarge"}
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # the backbone's normalization


def prepare(cfg, out_dir):
    """Write the store's train and val in the folder layout RF-DETR trains from.
    RF-DETR requires a test/ folder; val fills it, so test frames never reach training (scored only by make test)."""
    parts = store.by_part(store.read_frames(cfg["store"]))
    if not parts["train"] or not parts["val"]:
        raise SystemExit("train or val part is empty: import data and run the split step first")
    for part, name in SPLIT_DIRS.items():
        coco.write_split(cfg["store"], parts["val" if part == "test" else part], cfg["classes"], Path(out_dir) / name, ANNOTATIONS,
                         extra_categories=[DUMMY_CATEGORY])
    return Path(out_dir)


def model_class(size):
    """The rfdetr class of a config model.size; rfdetr is imported here so data steps run without torch."""
    import rfdetr

    return getattr(rfdetr, SIZES[size])


def train(cfg, dataset, out_dir):
    """Train from COCO-pretrained weights, or fine-tune from model.init, with the rfdetr_nano_1 settings.
    rfdetr writes its checkpoints and logs into out_dir; val picks the best epoch and stops early."""
    m, t = cfg["model"], cfg["train"]
    if any(t["augment"].values()):
        add_photometric_aug(t["augment"]["brightness"], t["augment"]["contrast"])
    kwargs = {}
    if m["resolution"]:
        kwargs["resolution"] = m["resolution"]
    if m["init"] != "coco":
        # rfdetr re-creates the class head when num_classes differs from the dataset's category count
        # (dummy included), so match it to keep the head the checkpoint was trained with.
        kwargs["pretrain_weights"] = str(Path(m["init"]).resolve())
        kwargs["num_classes"] = len(json.loads((Path(dataset) / "train" / ANNOTATIONS).read_text())["categories"])
    log = Path(out_dir) / TRAIN_LOG
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"training: one line per epoch; rfdetr's full output -> {log}")
    print(f"{'epoch':>5s} {'train loss':>10s} {'val loss':>9s} {'val AP50':>9s} {'val AP50-95':>11s}  (best of base / EMA)")
    with open(log, "w") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        model = model_class(m["size"])(**kwargs)
        model.callbacks["on_fit_epoch_end"].append(print_epoch)
        model.train(
            dataset_dir=str(dataset), output_dir=str(out_dir), device=t["device"],
            epochs=t["epochs"], batch_size=t["batch_size"], grad_accum_steps=t["grad_accum"], lr=t["lr"],
            early_stopping=True, early_stopping_patience=t["patience"], tensorboard=False, wandb=False,
            run_test=False,  # rfdetr would score its test/ folder after training; test is scored once, by make test
        )


def print_epoch(stats):
    """One console line per epoch from rfdetr's epoch stats; val scores are the better of base and EMA."""
    ap = [max(a, b) for a, b in zip(stats["test_coco_eval_bbox"], stats.get("ema_test_coco_eval_bbox", stats["test_coco_eval_bbox"]))]
    print(f"{stats['epoch']:5d} {stats['train_loss']:10.3f} {stats['test_loss']:9.3f} {ap[1]:9.3f} {ap[0]:11.3f}",
          file=sys.__stdout__, flush=True)


def add_photometric_aug(brightness, contrast):
    """Put a brightness / contrast jitter in front of rfdetr's train transforms (rfdetr itself only flips,
    resizes and crops). Boxes are unchanged; val and test are untouched. From All-Deep OD/od_train.py."""
    import rfdetr.datasets.coco as coco_mod
    import rfdetr.datasets.transforms as T
    from torchvision.transforms import ColorJitter

    jitter = ColorJitter(brightness=brightness, contrast=contrast)

    def jitter_image(img, target):
        """Jitter the image only; boxes stay as they are."""
        return jitter(img), target

    # rfdetr looks its transform builders up at call time, so wrapping the module globals reaches
    # every train DataLoader it builds.
    for name in ("make_coco_transforms", "make_coco_transforms_square_div_64"):
        orig = getattr(coco_mod, name)

        def patched(image_set, *a, _orig=orig, **kw):
            """rfdetr's transform builder, with the jitter first for the train split."""
            tf = _orig(image_set, *a, **kw)
            return T.Compose([jitter_image, tf]) if image_set == "train" else tf

        setattr(coco_mod, name, patched)


def checkpoint(cfg, out_dir):
    """The weights to score and export: best = best val mAP (as the All-Deep recipes), last = final epoch."""
    best = Path(out_dir) / "checkpoint_best_total.pth"
    return best if cfg["model"]["checkpoint"] == "best" and best.exists() else Path(out_dir) / "checkpoint.pth"


def predictor(cfg, ckpt):
    """f(rgb, conf_thr) -> [(x, y, w, h, score)] in pixels, from the checkpoint via rfdetr's own predict().
    Keeps only the real class (CLASS_INDEX; the dummy category shifts ids by one): check on the first run."""
    from PIL import Image

    model = model_class(cfg["model"]["size"])(pretrain_weights=str(ckpt))

    def predict(rgb, conf_thr):
        """Boxes of the real class above conf_thr, in pixels."""
        d = model.predict(Image.fromarray(rgb), threshold=conf_thr)
        return [(x1, y1, x2 - x1, y2 - y1, float(s))
                for (x1, y1, x2, y2), s, c in zip(d.xyxy.tolist(), d.confidence, d.class_id) if c == CLASS_INDEX]
    return predict


def export(cfg, ckpt, out_dir):
    """Checkpoint -> ONNX with the deployed models' interface + its engine config. Returns the ONNX path.
    RF-DETR's part is the raw graph and its outputs; the input side and the config come from core/training/interface.py."""
    import onnx

    from core.training import interface, runner

    (h, w), out_dir = cfg["data"]["frame_size"], Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    net_h, net_w = cfg["export"]["net_size"] or (h, w)
    rf = model_class(cfg["model"]["size"])(pretrain_weights=str(ckpt))
    num_queries = int(rf.model_config.num_queries)

    raw = export_raw(rf, net_h, net_w, out_dir / "model.raw.onnx")
    model = onnx.load(str(raw))
    interface.add_preprocessing(model, h, w, IMAGENET_MEAN, IMAGENET_STD, (net_h, net_w))
    add_outputs(model)
    interface.set_outputs(model, num_queries)
    onnx_path = out_dir / "model.onnx"
    onnx.save(model, str(onnx_path))
    raw.unlink()

    interface.write_engine_config(out_dir / "model.config.json", h, w, cfg["classes"][0])
    runner.check(onnx_path, h, w)
    return onnx_path


def export_raw(rf, height, width, out_path):
    """torch.onnx.export of the bare network at a fixed, possibly non-square input (float NCHW 'input' ->
    'dets' cxcywh normalized + 'labels' logits). rfdetr's own export only handles square inputs."""
    import torch

    if height % 32 or width % 32:
        raise ValueError(f"export size must be divisible by 32, got {height}x{width}")
    module = deepcopy(rf.model.model).cpu().eval()
    # The DINOv2 backbone bakes its positional embeddings for the shape in its .shape attribute;
    # point it at ours, else the trace keeps an antialiased bicubic resize ONNX opset 17 cannot map.
    for m in module.modules():
        if hasattr(m, "_export") and hasattr(m, "shape") and callable(getattr(m, "export", None)):
            m.shape = (height, width)
    if hasattr(module, "export"):
        module.export()
    # export()'s fast path for the baked embeddings only fires for square inputs; a rectangular one
    # falls through to a square-grid reshape and crashes. The baked ones fit whenever the token count does.
    for m in module.modules():
        if hasattr(m, "position_embeddings") and hasattr(m, "interpolate_pos_encoding"):
            m.interpolate_pos_encoding = types.MethodType(_baked_pos_encoding, m)

    with torch.no_grad():
        torch.onnx.export(module, torch.randn(1, 3, height, width), str(out_path), input_names=["input"],
                          output_names=["dets", "labels"], do_constant_folding=True, opset_version=17)
    return out_path


def _baked_pos_encoding(self, embeddings, height, width):
    """Replacement interpolate_pos_encoding: use the embeddings baked for the export size, refuse others."""
    if embeddings.shape[1] == self.position_embeddings.shape[1]:
        return self.position_embeddings.to(embeddings.dtype)
    raise RuntimeError(f"input {height}x{width} does not match the baked positional embeddings")


def add_outputs(model):
    """Map RF-DETR's outputs to the interface: 'dets' cxcywh -> 'boxes' [1, N, 1, 4] x1y1x2y2,
    'labels' logits -> 'confs' [1, N, 1], the sigmoid of the one real class (CLASS_INDEX)."""
    from onnx import helper

    from core.training.interface import const

    node = helper.make_node
    model.graph.node.extend([
        const("post/i0", [0], "int64"), const("post/i2", [2], "int64"), const("post/i4", [4], "int64"),
        const("post/c0", [CLASS_INDEX], "int64"), const("post/c1", [CLASS_INDEX + 1], "int64"),
        const("post/half", 0.5, "float32"),
        node("Slice", ["dets", "post/i0", "post/i2", "post/i2"], ["post/cxcy"], name="post/slice_cxcy"),
        node("Slice", ["dets", "post/i2", "post/i4", "post/i2"], ["post/wh"], name="post/slice_wh"),
        node("Mul", ["post/wh", "post/half"], ["post/half_wh"], name="post/half_wh"),
        node("Sub", ["post/cxcy", "post/half_wh"], ["post/x1y1"], name="post/x1y1"),
        node("Add", ["post/cxcy", "post/half_wh"], ["post/x2y2"], name="post/x2y2"),
        node("Concat", ["post/x1y1", "post/x2y2"], ["post/xyxy"], name="post/xyxy", axis=2),
        node("Unsqueeze", ["post/xyxy", "post/i2"], ["boxes"], name="post/boxes"),
        node("Sigmoid", ["labels"], ["post/probs"], name="post/sigmoid"),
        node("Slice", ["post/probs", "post/c0", "post/c1", "post/i2"], ["confs"], name="post/confs"),
    ])
