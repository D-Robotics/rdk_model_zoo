"""Write the hb_mapper yaml. --mode int16: every op that supports it runs int16 in/out and Softmax is
pinned to the BPU. --mode int8: toolchain defaults, Softmax on the BPU."""
import argparse, json, os
import onnx
ap = argparse.ArgumentParser()
ap.add_argument("--onnx", required=True); ap.add_argument("--calib", required=True)
ap.add_argument("--mode", choices=["int8", "int16"], default="int16")
ap.add_argument("--name", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--calibration", default="max"); ap.add_argument("--percentile", type=float, default=1.0, help="1.0 = never clip; clipping the massive activations breaks LayerNorm")
ap.add_argument("--per-channel", action="store_true")
ap.add_argument("--opt", default="O3"); ap.add_argument("--jobs", type=int, default=32)
a = ap.parse_args()
g = onnx.load(a.onnx, load_external_data=False).graph
shape = "x".join(str(d.dim_value) for d in g.input[0].type.tensor_type.shape.dim)
I16 = {"Conv", "Add", "Sub", "Mul", "Div", "ReduceMean", "Sqrt", "Erf", "MatMul", "Softmax", "Concat", "Slice", "Transpose", "Reshape",
       "Exp", "Relu", "Clip", "ReduceMax", "ReduceSum", "Reciprocal"}
info = {}
for n in g.node:
    if a.mode == "int16" and n.op_type in I16:
        info[n.name] = {"ON": "BPU", "InputType": "int16", "OutputType": "int16"}
    elif n.op_type == "Softmax":
        info[n.name] = {"ON": "BPU"}
if a.mode == "int16":
    # These tensors only feed a MatMul, which takes int8 anyway. Emitting int8 directly gives the same numbers
    # as int16 + requantise and halves the DDR traffic of the 784x784 attention maps.
    feeds = {}
    for n in g.node:
        for i in n.input:
            feeds.setdefault(i, []).append(n.op_type)
    for n in g.node:
        if n.name in info and n.op_type != "MatMul" and all(t == "MatMul" for t in feeds.get(n.output[0], ["-"])):
            info[n.name]["OutputType"] = "int8"
            if n.op_type in ("Transpose", "Reshape"):
                info[n.name]["InputType"] = "int8"
os.makedirs(a.out, exist_ok=True)
y = f"""model_parameters:
  onnx_model: '{os.path.abspath(a.onnx)}'
  march: 'bayes-e'
  layer_out_dump: False
  working_dir: '{os.path.abspath(a.out)}'
  output_model_file_prefix: '{a.name}'
  node_info: {json.dumps(info)}
input_parameters:
  input_name: '{g.input[0].name}'
  input_type_rt: 'featuremap'
  input_layout_rt: 'NCHW'
  input_type_train: 'featuremap'
  input_layout_train: 'NCHW'
  input_shape: '{shape}'
  norm_type: 'no_preprocess'
calibration_parameters:
  cal_data_dir: '{os.path.abspath(a.calib)}'
  cal_data_type: 'float32'
  calibration_type: '{a.calibration}'
{f"  max_percentile: {a.percentile}" if a.calibration == "max" else ""}
  per_channel: {a.per_channel}
compiler_parameters:
  compile_mode: 'latency'
  debug: False
  optimize_level: '{a.opt}'
  jobs: {a.jobs}
"""
p = os.path.join(a.out, "config.yaml"); open(p, "w").write(y); print(p, len(info), "node overrides")
