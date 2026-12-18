"""Prepare official YOLOv3 and YOLOv5 v2.0/v7.0 raw-head ONNX and X5 calibration.

Calibration and export are separate processes so upstream's `utils` package
cannot shadow this repository's runtime helpers. Source/checkpoint acquisition
is explicit; this script never installs dependencies or downloads weights.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import types

PROFILES = {
    "yolov3-spp-v7.0": ("915bbf294bb74c859f0b41f1c23bc395014ea679", "c79836b6b21e39bca1fa83b090ac36776878d7cc51d2c68904b817db67164de8"),
    "yolov3-tiny-v7.0": ("915bbf294bb74c859f0b41f1c23bc395014ea679", "01342ff2a552509c9c8f1cf52b2f78ab40b9de9ae606478cdb993385ba525ad4"),
    "yolov3-v7.0": ("915bbf294bb74c859f0b41f1c23bc395014ea679", "ba6568ba6a771d99e71546595079f93de7c69701ba483853dbefef4fc2750160"),
    "n6-v7.0": ("915bbf294bb74c859f0b41f1c23bc395014ea679", "496c05a2b991da15acc6c4408c63da287f2513a46c6756618776d4dd71170781"),
    "s6-v7.0": ("915bbf294bb74c859f0b41f1c23bc395014ea679", "95bda9019ada63f37338308d0c81a66047a6fbaba061abaff271ba9334cf2a6f"),
    "m6-v7.0": ("915bbf294bb74c859f0b41f1c23bc395014ea679", "7afe7fa0f29a8351467200a2a5a33c7996d1155ed6636c7edd8ca70b14951c64"),
    "l6-v7.0": ("915bbf294bb74c859f0b41f1c23bc395014ea679", "b357b77f646b0190912985937c44e2923441369d5fda69ba86da2aa919212618"),
    "x6-v7.0": ("915bbf294bb74c859f0b41f1c23bc395014ea679", "257c991b216d625427dc4d9c7c76d6c6d93cf3732797538da34bdc02f97bfef0"),
    "s-v2.0": ("2a149a48d65bf4d358d4289058ef6066cda8c7c9", "9713ecb6fb0ff7af408e280599232bc18bbed32a2cdce956eac003b11a123eb3"),
    "n-v7.0": ("915bbf294bb74c859f0b41f1c23bc395014ea679", "4f180cf23ba0717ada0badd6c685026d73d48f184d00fc159c2641284b2ac0a3"),
    "l-v7.0": ("915bbf294bb74c859f0b41f1c23bc395014ea679", "2f603b7354c25454d1270663a14d8ddc1eea98e5eebc1d84ce0c6e3150fa155f"),
    "m-v7.0": ("915bbf294bb74c859f0b41f1c23bc395014ea679", "61d933360ba5a7733a36764996c800287d973889d875227f5beedd2473a97a56"),
    "s-v7.0": ("915bbf294bb74c859f0b41f1c23bc395014ea679", "8b3b748c1e592ddd8868022e8732fde20025197328490623cc16c6f24d0782ee"),
    "x-v7.0": ("915bbf294bb74c859f0b41f1c23bc395014ea679", "9f27a794fa0308e2606f90565164571d6f0a0ba18a3ce2e5e5d323b71c157859"),
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def calibrate(args):
    import cv2
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from samples.vision.yolov5.runtime.python.detection import resized_image
    side = args.side
    source = args.images.resolve()
    manifest = json.loads((source / "manifest.json").read_text())
    assert manifest["count"] == 200 and manifest["seed"] == 42 and len(manifest["images"]) == 200
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "rgb_f32").mkdir()
    rows = []
    for row in manifest["images"]:
        p = source / row["name"]
        assert sha(p) == row["sha256"], p
        # Match X5's actual stretch geometry, including INTER_NEAREST.
        pixels = resized_image(cv2.imread(str(p)), side, side, 0)
        x = np.ascontiguousarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None], dtype=np.float32)
        assert x.shape == (1, 3, side, side) and np.isfinite(x).all()
        dest = out / "rgb_f32" / (p.stem + ".bin")
        x.tofile(dest)
        rows.append({"source": str(p), "source_sha256": row["sha256"], "tensor": str(dest),
                     "sha256": sha(dest), "shape": list(x.shape), "dtype": "float32", "min": float(x.min()), "max": float(x.max())})
    report = {"count": 200, "seed": 42, "source_manifest_sha256": sha(source / "manifest.json"),
              "runtime_preprocess_sha256": sha(Path(__file__).resolve().parents[1] / "runtime/python/detection.py"),
              "geometry": "X5 stretch INTER_NEAREST", "color": "RGB", "normalization": "raw 0..255; compiler /255 once", "images": rows}
    (out / "calibration-manifest.json").write_text(json.dumps(report, indent=2) + "\n")


def export(args):
    import os
    os.environ["YOLOv5_AUTOINSTALL"] = "false"
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    import yaml
    source, checkpoint = args.source.resolve(), args.checkpoint.resolve()
    commit, digest = PROFILES[args.variant]
    assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == commit
    assert not subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True).strip()
    assert sha(checkpoint) == digest
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(source))
    torch.set_num_threads(2)
    if args.disable_mkldnn:
        torch.backends.mkldnn.enabled = False
    # Official historical checkpoints contain serialized model classes.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = (payload.get("ema") or payload["model"]).float().eval()
    for layer in model.modules():
        if isinstance(layer, torch.nn.Upsample) and not hasattr(layer, "recompute_scale_factor"):
            layer.recompute_scale_factor = None
    head = model.model[-1]
    head.export = False
    tiny = args.variant == "yolov3-tiny-v7.0"
    p6 = args.variant.endswith("6-v7.0")
    side = 1280 if p6 else 640
    strides = [16, 32] if tiny else [8, 16, 32, 64] if p6 else [8, 16, 32]
    np.testing.assert_array_equal(head.stride.numpy(), strides)
    assert head.nc == 80 and head.nl == len(strides) and head.na == 3
    anchors = (head.anchors * head.stride.view(-1, 1, 1)).detach().numpy()
    np.testing.assert_allclose(anchors.reshape(-1),
        [10,14,23,27,37,58,81,82,135,169,344,319] if tiny else
        [19,27,44,40,38,94,96,68,86,152,180,137,140,301,303,264,238,542,436,615,739,380,925,792]
        if p6 else [10,13,16,30,33,23,30,61,62,45,59,119,116,90,156,198,373,326])
    cal = json.loads((args.calibration.resolve() / "calibration-manifest.json").read_text())
    cases = []
    for i in [0, 52, 143]:
        row = cal["images"][i]
        assert sha(row["tensor"]) == row["sha256"]
        cases.append((row["source"], np.fromfile(row["tensor"], np.float32).reshape(1, 3, side, side) / 255))
    cases.append(("random-seed42", np.random.default_rng(42).random((1,3,side,side), dtype=np.float32)))
    references = []
    with torch.no_grad():
        for _, x in cases:
            result = model(torch.from_numpy(x))
            raw = result[1]
            assert len(raw) == len(strides) and np.isfinite(result[0].numpy()).all()
            references.append([r.permute(0,2,3,1,4).reshape(1,r.shape[2],r.shape[3],255).numpy().copy() for r in raw])

    def raw_heads(self, features):
        return tuple(self.m[i](features[i]).permute(0,2,3,1).contiguous() for i in range(self.nl))

    head.forward = types.MethodType(raw_heads, head)
    names = ["medium", "big"] if tiny else ["small", "medium", "big"] + (["p6"] if p6 else [])
    graph = out / "model.onnx"
    with torch.no_grad():
        for (_, x), expected in zip(cases, references):
            for actual, target in zip(model(torch.from_numpy(x)), expected):
                np.testing.assert_allclose(actual.numpy(), target, rtol=0, atol=0)
        torch.onnx.export(model, torch.from_numpy(cases[0][1]), str(graph), input_names=["images"],
                          output_names=names, opset_version=11, dynamo=False, do_constant_folding=not args.no_fold)
    onnx.checker.check_model(str(graph))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    if args.no_ort_optimizations:
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].shape == [1,3,side,side]
    expected_shapes = [[1, side // stride, side // stride, 255] for stride in strides]
    if not tiny:
        assert [o.shape for o in session.get_outputs()] == expected_shapes
    checks = []
    for (name, x), expected in zip(cases, references):
        actual = session.run(None, {"images": x})
        assert [list(a.shape) for a in actual] == expected_shapes
        errors = []
        for a, b in zip(actual, expected):
            assert np.isfinite(a).all() and np.isfinite(b).all()
            np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-4)
            errors.append(float(np.max(np.abs(a-b))))
        checks.append({"input": name, "finite": True, "head_max_abs_error": errors})
    if tiny:
        # The asymmetric pool pad can leave symbolic output dimensions in
        # opset 11. Concretize only after all four unmodified ORT runs agree.
        proto = onnx.load(str(graph))
        assert [o.name for o in proto.graph.output] == names
        for output, shape in zip(proto.graph.output, expected_shapes):
            dims = output.type.tensor_type.shape.dim
            assert len(dims) == len(shape)
            for dim, value in zip(dims, shape):
                assert not dim.HasField("dim_value") or dim.dim_value == value
                dim.dim_value = value
        onnx.checker.check_model(proto)
        onnx.save(proto, str(graph))
        session = ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])
        assert [o.shape for o in session.get_outputs()] == expected_shapes
        for (_, x), expected in zip(cases, references):
            for a, b in zip(session.run(names, {"images": x}), expected):
                np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-4)
    size, tag = args.variant.split("-v")
    family = size if size.startswith("yolov3") else f"yolov5{size}"
    prefix = f"{family}_tag_v{tag}_native_{side}x{side}_bayese_nv12_20261102"
    config = {"model_parameters": {"onnx_model": str(graph), "march": "bayes-e", "layer_out_dump": False,
               "working_dir": str(out / "compiled"), "output_model_file_prefix": prefix},
              "input_parameters": {"input_name": "images", "input_type_rt": "nv12", "input_space_and_range": "bt601_video",
               "input_type_train": "rgb", "input_layout_train": "NCHW", "input_shape": f"1x3x{side}x{side}", "norm_type": "data_scale", "scale_value": str(1/255)},
              "calibration_parameters": {"cal_data_dir": str(args.calibration.resolve() / "rgb_f32"), "cal_data_type": "float32", "calibration_type": "default"},
              "compiler_parameters": {"compile_mode": "latency", "core_num": 1, "input_source": {"images":"pyramid"}, "debug": False, "optimize_level":"O3", "jobs":2}}
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    report = {"variant":args.variant,"source_commit":commit,"checkpoint_sha256":digest,"license":"GPL-3.0",
              "onnx_sha256":sha(graph),"config_sha256":sha(out / "config.yaml"),"exporter_sha256":sha(__file__),
              "checkpoint_size":checkpoint.stat().st_size,"torch":torch.__version__,"onnxruntime":ort.__version__,
              "raw_head_patch_bit_exact":True,"reference":"official eval decoded+raw outputs; raw heads permuted to NHWC before export-only patch",
              "checks":checks,"passed":True,"atol":1e-4,"rtol":1e-3,"output_names":names,"prefix":prefix}
    report.update(strides=strides, anchors=anchors.tolist(), input_side=side)
    report["ort_optimizations"] = not args.no_ort_optimizations
    report["constant_folding"] = not args.no_fold
    report["mkldnn_enabled"] = torch.backends.mkldnn.enabled
    (out / "export-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cal = commands.add_parser("calibrate")
    cal.add_argument("--side", type=int, choices=(640, 1280), default=640)
    cal.add_argument("--images", type=Path, required=True)
    cal.add_argument("--output", type=Path, required=True)
    exp = commands.add_parser("export")
    exp.add_argument("--no-fold", action="store_true", help="Preserve batch normalization during export")
    exp.add_argument("--no-ort-optimizations", action="store_true",
                     help="Validate the unoptimized ONNX graph with the same numerical tolerances")
    exp.add_argument("--disable-mkldnn", action="store_true",
                     help="Use PyTorch native CPU kernels for the reference and export checks")
    exp.add_argument("--source", type=Path, required=True)
    exp.add_argument("--checkpoint", type=Path, required=True)
    exp.add_argument("--variant", choices=PROFILES, required=True)
    exp.add_argument("--calibration", type=Path, required=True)
    exp.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    return calibrate(args) if args.command == "calibrate" else export(args)


if __name__ == "__main__":
    main()
