"""TensorRT YOLO pose inference; image processing and suppression use CuPy."""
from pathlib import Path

import cupy as cp
import tensorrt as trt
from cupyx.scipy.ndimage import map_coordinates


class GaugeEngine:
    def __init__(self, path, confidence, keypoint_confidence, iou):
        self.confidence = confidence
        self.keypoint_confidence = keypoint_confidence
        self.iou = iou
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise ValueError("Could not deserialize TensorRT engine")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Could not create TensorRT execution context")
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("Expected one input and one raw YOLO pose output")
        self.input_name, self.output_name = inputs[0], outputs[0]
        shape = tuple(self.engine.get_tensor_shape(self.input_name))
        if len(shape) != 4 or shape[1] != 3 or shape[2] <= 0 or shape[3] <= 0 or shape[0] not in (-1, 8):
            raise ValueError("Engine input must be NCHW with batch 8 (or dynamic batch) and fixed spatial dimensions")
        self.height, self.width = shape[2:]
        if shape[0] == -1 and not self.context.set_input_shape(self.input_name, (8, 3, self.height, self.width)):
            raise ValueError("Engine optimization profile does not support batch size 8")
        self.input_dtype = cp.dtype(trt.nptype(self.engine.get_tensor_dtype(self.input_name)))
        self.output_dtype = cp.dtype(trt.nptype(self.engine.get_tensor_dtype(self.output_name)))
        if self.input_dtype not in (cp.dtype('float16'), cp.dtype('float32')):
            raise ValueError("Engine must have FP16 or FP32 input")

    def infer(self, image):
        image = cp.asarray(image)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != cp.uint8:
            raise ValueError("frame image must be HWC BGR uint8")
        h, w = image.shape[:2]
        if not h or not w:
            raise ValueError("frame image must not be empty")
        scale = min(self.width / w, self.height / h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        left, top = (self.width - nw) // 2, (self.height - nh) // 2
        # Match the half-pixel sampling used by standard bilinear image resizing.
        yy = cp.clip((cp.arange(nh, dtype=cp.float32) + .5) * h / nh - .5, 0, h - 1)
        xx = cp.clip((cp.arange(nw, dtype=cp.float32) + .5) * w / nw - .5, 0, w - 1)
        grid = cp.stack(cp.meshgrid(yy, xx, indexing='ij'))
        batch = cp.full((8, 3, self.height, self.width), 114 / 255, dtype=self.input_dtype)
        for channel in range(3):
            resized = map_coordinates(image[:, :, 2 - channel].astype(cp.float32), grid, order=1, mode='nearest')
            batch[:, channel, top:top + nh, left:left + nw] = (resized / 255).astype(self.input_dtype)
        shape = tuple(self.context.get_tensor_shape(self.output_name))
        if any(x < 0 for x in shape):
            raise ValueError(f"Unresolved TensorRT output shape: {shape}")
        output = cp.empty(shape, dtype=self.output_dtype)
        self.context.set_tensor_address(self.input_name, batch.data.ptr)
        self.context.set_tensor_address(self.output_name, output.data.ptr)
        stream = cp.cuda.get_current_stream()
        if not self.context.execute_async_v3(stream.ptr):
            raise RuntimeError("TensorRT inference failed")
        # Raw Ultralytics YOLO pose export: [batch, 5 + 3*k, candidates].
        if output.ndim != 3 or output.shape[0] != 8:
            raise ValueError(f"Expected raw batched YOLO pose output, got {shape}")
        pred = output[0].astype(cp.float32)
        if pred.shape[0] > pred.shape[1]:
            pred = pred.T
        if pred.shape[0] < 11 or (pred.shape[0] - 5) % 3:
            raise ValueError(f"Expected one-class YOLO pose output with at least two keypoints, got {shape}")
        pred = pred[:, pred[4] >= self.confidence].T
        if not len(pred):
            return []
        xywh = pred[:, :4]
        boxes = cp.stack((xywh[:, 0] - xywh[:, 2]/2, xywh[:, 1] - xywh[:, 3]/2,
                          xywh[:, 0] + xywh[:, 2]/2, xywh[:, 1] + xywh[:, 3]/2), axis=1)
        order = cp.argsort(pred[:, 4])[::-1]
        keep = []
        while order.size:
            i = int(order[0].item())
            keep.append(i)
            rest = order[1:]
            if not rest.size:
                break
            lo = cp.maximum(boxes[i, :2], boxes[rest, :2])
            hi = cp.minimum(boxes[i, 2:], boxes[rest, 2:])
            wh = cp.maximum(hi - lo, 0)
            intersection = wh[:, 0] * wh[:, 1]
            area = cp.maximum(boxes[:, 2] - boxes[:, 0], 0) * cp.maximum(boxes[:, 3] - boxes[:, 1], 0)
            union = area[i] + area[rest] - intersection
            order = rest[intersection / cp.maximum(union, 1e-9) <= self.iou]
        selected = pred[cp.asarray(keep)]
        selected_boxes = boxes[cp.asarray(keep)]
        selected = selected[(selected[:, 7] >= self.keypoint_confidence) & (selected[:, 10] >= self.keypoint_confidence)]
        selected_boxes = selected_boxes[(pred[cp.asarray(keep), 7] >= self.keypoint_confidence) & (pred[cp.asarray(keep), 10] >= self.keypoint_confidence)]
        if not len(selected):
            return []
        # Scale x/y independently to account for rounded letterbox dimensions.
        selected_boxes[:, [0, 2]] = cp.clip((selected_boxes[:, [0, 2]] - left) * w / nw, 0, w)
        selected_boxes[:, [1, 3]] = cp.clip((selected_boxes[:, [1, 3]] - top) * h / nh, 0, h)
        selected[:, [5, 8]] = (selected[:, [5, 8]] - left) * w / nw
        selected[:, [6, 9]] = (selected[:, [6, 9]] - top) * h / nh
        packed = cp.concatenate((selected_boxes, selected[:, 4:11]), axis=1)
        return cp.asnumpy(packed).tolist()

    def close(self):
        self.context = None
        self.engine = None
        self.runtime = None
