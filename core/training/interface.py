"""The ONNX interface the deployed detectors use, which every export keeps, and the model-independent steps to reach it.

The drone's model compiler and the service's YoloObjectDetection (and with it TEV-10040's
run_evaluation.py) run any ONNX that has:
    input  'input'  uint8 NHWC [1, H, W, 3], RGB, preprocessing inside the graph
    output 'boxes'  float [1, N, 1, 4], normalized x1y1x2y2
    output 'confs'  float [1, N, 1], class confidence
plus a config.json next to it for the TensorRT engine build.

A model adapter (core/training/models) exports its own raw graph and maps its own outputs to boxes / confs;
the input side, the output declaration and the config come from here. core/training/runner.py runs the result.
From All-Deep OD/export_onnx.py.
"""
import json

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

INPUT = "input"


def add_preprocessing(model, height, width, mean, std, net_size=None):
    """Put the interface's input in front of a graph whose float NCHW input is named INPUT.

    New input: INPUT, uint8 NHWC [1, height, width, 3]. Then Cast -> Transpose -> [Resize] -> Mul -> Sub
    gives (x / 255 - mean) / std, the normalization the network was trained with. TensorRT needs the
    uint8 input to feed a Cast directly: a Transpose on uint8 fails at engine build.
    net_size (h, w): when it differs from the frame, an in-graph bilinear Resize runs the network at that
    size (a faster engine) while the input stays the camera frame; normalized boxes need no fix-up.
    """
    g = model.graph
    for node in g.node:
        node.input[:] = ["pre/normalized" if t == INPUT else t for t in node.input]
    del g.input[:]
    g.input.append(helper.make_tensor_value_info(INPUT, TensorProto.UINT8, [1, height, width, 3]))

    mean, std = np.asarray(mean, np.float64), np.asarray(std, np.float64)
    nodes = [
        helper.make_node("Cast", [INPUT], ["pre/float_nhwc"], name="pre/cast", to=TensorProto.FLOAT),
        helper.make_node("Transpose", ["pre/float_nhwc"], ["pre/float"], name="pre/nhwc_to_nchw", perm=[0, 3, 1, 2]),
    ]
    src = "pre/float"
    if net_size and tuple(net_size) != (height, width):
        g.initializer.append(numpy_helper.from_array(np.array([1, 3, *net_size], np.int64), "pre/net_size"))
        nodes.append(helper.make_node("Resize", [src, "", "", "pre/net_size"], ["pre/resized"], name="pre/resize",
                                      mode="linear", coordinate_transformation_mode="half_pixel"))
        src = "pre/resized"
    nodes += [
        helper.make_node("Mul", [src, "pre/scale"], ["pre/scaled"], name="pre/mul"),
        helper.make_node("Sub", ["pre/scaled", "pre/bias"], ["pre/normalized"], name="pre/sub"),
    ]
    g.initializer.extend([
        numpy_helper.from_array((1 / (255 * std)).astype(np.float32).reshape(1, 3, 1, 1), "pre/scale"),
        numpy_helper.from_array((mean / std).astype(np.float32).reshape(1, 3, 1, 1), "pre/bias"),
    ])
    for i, node in enumerate(nodes):
        g.node.insert(i, node)


def const(name, value, dtype):
    """A Constant node; for the model adapters' output mapping."""
    return helper.make_node("Constant", [], [name], name=f"{name}_node",
                            value=numpy_helper.from_array(np.array(value, dtype), name))


def set_outputs(model, num_boxes):
    """Declare 'boxes' and 'confs' as the only graph outputs; the adapter must have added nodes making them."""
    g = model.graph
    del g.output[:]
    g.output.extend([
        helper.make_tensor_value_info("boxes", TensorProto.FLOAT, [1, num_boxes, 1, 4]),
        helper.make_tensor_value_info("confs", TensorProto.FLOAT, [1, num_boxes, 1]),
    ])
    onnx.checker.check_model(model, full_check=False)


def write_engine_config(path, height, width, class_name, score_threshold=0.1, iou_threshold=0.5, max_boxes=100):
    """config.json for the TensorRT engine build, in the exact shape of the deployed rfdetr_nano_1.
    
    The compiler adds EfficientNMS to the graph (nms_config), and the engine then outputs num_detections /
    detection_boxes / detection_scores / detection_classes. nms_config.score_threshold is the score floor
    baked into the engine (0.1 for rfdetr_nano_1; per-site values do not reach the GPU).
    confidence_threshold / nms_threshold are the runner's fields; set confidence_threshold before deploying
    (All-Deep RECIPES.md). From All-Deep OD/export_onnx.py."""
    shape = lambda *s: {"min_shape": list(s), "opt_shape": list(s), "max_shape": list(s)}
    cfg = {
        "input_size": [width, height],
        "confidence_threshold": 0.5,
        "nms_threshold": 0.5,
        "letter_box": False,
        "preprocessor_name": "NoPreProcess",
        "model_class_type": "YoloRunner",
        "classes_id_dict": {"0": class_name},
        "onnx_config": {
            "tensor_input_name": ["input"],
            "tensor_output_name": ["num_detections", "detection_boxes", "detection_scores", "detection_classes"],
            "max_workspace_size": 1073741824,
            "type": "NHWC",
            "input_shapes": {"input": shape(1, height, width, 3)},
            "output_shapes": {
                "num_detections": shape(1, 1),
                "detection_boxes": shape(1, max_boxes, 4),
                "detection_scores": shape(1, max_boxes),
                "detection_classes": shape(1, max_boxes),
            },
            "fp16_mode": True,
            "int8_mode": False,
            "int8_param": None,
            "device_id": 0,
            "nms_config": {
                "use_efficient_nms": True,
                "score_threshold": score_threshold,
                "iou_threshold": iou_threshold,
                "max_output_boxes": max_boxes,
                "background_class": -1,
                "score_activation": False,
                "box_coding": 0,
            },
        },
    }
    path.write_text(json.dumps(cfg, indent=2))
    return path
