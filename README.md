# Gauge TensorRT runtime

Install this directory in the runtime environment (`pip install ./package`). Install a CuPy wheel matching the CUDA version on the host; `pyproject.toml` specifies CUDA 12. Supply a TensorRT engine exported from the project's `gauge_pose` model, built for the target GPU and TensorRT version. The engine must have one FP16 or FP32 NCHW input with fixed spatial dimensions and batch 8 (or a dynamic batch profile supporting 8), and one raw, one-class Ultralytics YOLO pose output `[8, 5 + 3*K, candidates]` with at least two keypoints (center, needle tip). End-to-end/NMS exports and engines with other layouts are not supported. No engine is included.

Enable entry point `cv.gauge` with runtime config, for example:

```json
{"engine_path": "/models/gauge_pose.engine", "confidence": 0.3, "keypoint_confidence": 0.3, "iou_threshold": 0.45}
```

An example host registry entry is provided in `registry.yaml`. Set `engine_path` to the engine location on the deployment host and add the entry to the host's runtime registry.

A session can provide minimum and maximum reference points as point zones. Their `zone_name` identifies the reference, and their coordinates are normalized to the source image width and height:

```json
{"session_id":"s1", "camera_id":"camera1", "capability":"cv.gauge",
 "config":{"angle_change_threshold":1.0},
 "zones":[{"zone_id":14, "zone_name":"minimum point", "type":"point", "points":[[0.2,0.8]]},
          {"zone_id":15, "zone_name":"maximum point", "type":"point", "points":[[0.8,0.8]]}],
 "output":{"nonevent_metadata":true}}
```

Both point zones are required. With no polygon zone, the highest-confidence gauge in the frame is reported with zone ID `gauge`. If polygon zones are also provided, the point references apply to each polygon. Polygon vertices use source-image pixel coordinates.

Alternatively, each polygon can provide its own minimum and maximum reference points in pixel coordinates:

```json
{"session_id":"s1", "camera_id":"camera1", "capability":"cv.gauge",
 "config":{"angle_change_threshold":1.0},
 "zones":[{"id":"gauge1", "points":[[10,10],[400,10],[400,400],[10,400]],
           "min_point":[90,300], "max_point":[320,300]}],
 "output":{"nonevent_metadata":true}}
```

Choose points on the gauge scale, not numeric labels. The highest-confidence detected gauge whose bounding-box center is inside the zone is used. Angles are degrees counterclockwise from the positive x-axis, with image y inverted. The runtime uses the bounding-box center and needle-tip keypoint, matching the existing reader. It emits an event on the first valid detection and when the circular angular difference from the last event reaches the session threshold; disappearance alone does not emit an event. A sequence or timestamp reset clears event state. Snapshot data includes current, min and max angles; it does not calculate pressure or run OCR. Each session has independent event state. No event image is attached; the host can save trigger frames using event boxes.

The host interface submits one frame per `process_frame` call. To support a fixed batch-eight engine without retaining borrowed frames or delaying events, this runtime repeats that frame across all eight batch slots and reads the first result. This is batch-eight inference, not batching eight independent camera frames, and it does not improve throughput. Input preprocessing, inference, filtering, NMS and coordinate transforms run on the GPU; compact detections are copied to CPU for session zone and event logic. CPU frames are uploaded with CuPy. The host must select the CUDA device before constructing the runtime and synchronize borrowed GPU frames as described in `runtime-package.md`.
