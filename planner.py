"""Pyodide worker entry point. All volumes live in the worker's memory."""
import json
import os
import sys
from pathlib import Path

import js
import numpy as np
from pyodide.ffi import run_sync, to_js

sys.path[:0] = ["/app", "/app/human_eval"]
sys.argv = ["browser"]
from tool import planning_compute
from web import planners


def as_bytes(array):
    return to_js(memoryview(np.ascontiguousarray(array)).cast("B"))


class BrowserGPU:
    adapter = "WebGPU"

    def upload(self, data):
        return js.gpuUpload(as_bytes(data))

    def run(self, name, source, params, count, points=None):
        result = run_sync(js.gpuRun(name, source, as_bytes(params), count, points))
        return np.frombuffer(result.to_py(), dtype="<u4")


os.environ["AUTOPLAN_COMPUTE"] = "webgpu"
planning_compute._GPU = BrowserGPU()


def center_only(volumes, **kwargs):
    centers = [aff[:3, :3] @ ((np.array(data.shape)-1)/2) + aff[:3, 3] for data, aff, *_ in volumes]
    return b"", np.mean(centers, axis=0).tolist()


# Rendering is performed by the page, using the same world coordinates.
planners._pack = center_only


def plan(request):
    req = json.loads(request)
    task = req["task"]
    volumes = []
    centers = []
    for i, info in enumerate(req["volumes"]):
        labels = np.frombuffer(Path(f"/tmp/{i}.raw").read_bytes(), np.uint8).reshape(info["shape"]).astype(np.int16)
        affine = np.array(info["affine"], float)
        body = np.argwhere(labels == 7)
        if not len(body):
            raise ValueError("未分割出椎体，请检查输入 CT。")
        centers.append(affine[:3, :3] @ body.mean(axis=0) + affine[:3, 3])
        volumes.extend((labels, affine, np.linalg.norm(affine[:3, :3], axis=0)))
    if len(centers) == 2:
        delta = centers[0] - centers[1]
        if delta[2] <= 0 or np.linalg.norm(delta) > 80:
            raise ValueError("两个椎体的空间位置不符合所选节段，请检查层级和原始坐标。")
        scene = planners.build_scene(task, segment_volume=tuple(volumes))
    else:
        scene = planners.build_scene(task, single_volume=tuple(volumes))
    result = scene.public_state()
    if task["procedure"] == "pedicle_screw":
        screw = scene.ctx["plan"]
        result["screw"] = {key: screw.get(key) for key in (
            "visualization_only", "display_diameter_mm", "length_mm", "max_length_mm")}
    for key in ("surface_cloud", "hint", "sliders"):
        result.pop(key, None)
    result["coordinates"] = "NIfTI RAS+ (mm)"
    return json.dumps(result, allow_nan=False, default=lambda value: value.tolist())
