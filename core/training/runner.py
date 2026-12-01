"""Run an exported model the way the deployed models are fed: one uint8 RGB frame in, boxes + confidences out,
then greedy NMS. nms() and the decoding follow All-Deep OD/eval/test_onnx_on_data.py; check() follows
All-Deep OD/export_onnx.py verify()."""
import numpy as np
import onnxruntime as ort
from PIL import Image


def read_rgb(path):
    """An image file as an RGB uint8 array, the input the model takes."""
    return np.asarray(Image.open(path).convert("RGB"))


def nms(boxes, scores, iou_thr):
    """Greedy NMS. boxes: (N, 4) x1y1x2y2. Returns the indices to keep."""
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order, keep = scores.argsort()[::-1], []
    while order.size:
        i, rest = order[0], order[1:]
        keep.append(int(i))
        iw = np.maximum(0.0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]))
        ih = np.maximum(0.0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]))
        inter = iw * ih
        order = rest[inter / np.maximum(1e-9, areas[i] + areas[rest] - inter) <= iou_thr]
    return keep


class Detector:
    """An exported model, called on one frame at a time."""

    def __init__(self, onnx_path):
        """Load the ONNX on the GPU when onnxruntime has one, else on the CPU."""
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self.sess = ort.InferenceSession(str(onnx_path), providers=providers)
        self.input = self.sess.get_inputs()[0].name

    def __call__(self, rgb, conf_thr, nms_thr):
        """[(x, y, w, h, score)] in pixels (COCO bbox) for one HxWx3 uint8 RGB frame."""
        h, w = rgb.shape[:2]
        boxes, confs = self.sess.run(["boxes", "confs"], {self.input: rgb[None].astype(np.uint8)})
        boxes, scores = boxes[0, :, 0, :], confs[0].max(axis=1)
        keep = scores >= conf_thr
        boxes, scores = boxes[keep], scores[keep]
        if not len(boxes):
            return []
        keep = nms(boxes, scores, nms_thr)
        boxes = np.clip(boxes[keep] * [w, h, w, h], 0, [w, h, w, h])
        return [(x1, y1, x2 - x1, y2 - y1, float(s))
                for (x1, y1, x2, y2), s in zip(boxes.tolist(), scores[keep]) if x2 > x1 and y2 > y1]


def check(onnx_path, height, width):
    """Fail unless the model takes a random uint8 frame and returns finite outputs of the interface's shapes."""
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    boxes, confs = sess.run(["boxes", "confs"], {"input": np.random.randint(0, 256, (1, height, width, 3), np.uint8)})
    assert boxes.ndim == 4 and boxes.shape[2:] == (1, 4), f"boxes shape {boxes.shape}"
    assert confs.ndim == 3 and confs.shape[2] == 1, f"confs shape {confs.shape}"
    assert np.isfinite(boxes).all() and np.isfinite(confs).all(), "non-finite outputs"
