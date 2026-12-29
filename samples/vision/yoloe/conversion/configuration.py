# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Generate target-specific PTQ configurations, with optional X5 INT16 classification."""

MARCHES = {"x5": "bayes-e", "s100": "nash-e", "s100p": "nash-m", "s600": "nash-p"}
ATTENTION_NODE = "/model.10/m/m.0/attn/Softmax"


def classification_convs(path):
    """Resolve the three PF classification outputs to their own named convolutions."""
    import onnx

    nodes = onnx.load(str(path)).graph.node
    producers = {out: node for node in nodes for out in node.output}
    names = []
    for stride in (8, 16, 32):
        output = producers.get(f"cls_{stride}")
        if output is None or output.op_type != "Transpose" or len(output.input) != 1:
            raise ValueError("Expected cls output from NHWC Transpose")
        conv = producers.get(output.input[0])
        if (conv is None or conv.op_type != "Conv" or not conv.name
                or sum(node.name == conv.name for node in nodes) != 1
                or conv.name in names):
            raise ValueError("Expected distinct named classification convolutions")
        names.append(conv.name)
    return names


def make_config(selection, root, graph, *, int16_convs=()):
    """Keep source compile policies but omit all output-removal requests.

    Floating output precision is an intent until inspected on the compiled model.
    The variant name is caller-declared; graph shapes do not certify architecture.
    """
    target = selection.target
    if int16_convs and (target != "x5" or len(set(int16_convs)) != 3
                        or selection.variant not in ("11s", "11m", "11l", "v8s", "v8m", "v8l")):
        raise ValueError("INT16 classification requires X5 PF11/v8 and three convolutions")
    march = MARCHES[target]
    prefix = (
        f'yoloe_{selection.variant}_seg_pf_{march.replace("-", "")}_640x640_nv12_float'
    )
    model = {
        "onnx_model": str(root / "source/model.onnx"),
        "march": march,
        "working_dir": str(root / "compiler_output"),
        "output_model_file_prefix": prefix,
    }
    inputs = {
        "input_name": "images",
        "input_shape": "1x3x640x640",
        "input_type_rt": "nv12",
        "input_type_train": "rgb",
        "input_layout_train": "NCHW",
        # OE parses normalization values as scalar/list strings.
        "scale_value": str(1 / 255),
    }
    calibration = {
        "cal_data_dir": str(root / "calibration"),
        "cal_data_type": "float32",
    }
    compiler = {"jobs": 4, "compile_mode": "latency", "core_num": 1}
    warnings = []
    if target == "x5":
        inputs["norm_type"] = "data_scale"
        calibration["calibration_type"] = "default"
        calibration["preprocess_on"] = False
        compiler.update(
            debug=False, optimize_level="O3", input_source={"images": "pyramid"}
        )
        model["layer_out_dump"] = False
        attention_nodes = [ATTENTION_NODE]
        if selection.variant == "11l":
            attention_nodes.append("/model.10/m/m.1/attn/Softmax")
        overrides = {}
        for name in attention_nodes:
            if name in graph["softmax_nodes"]:
                overrides[name] = {
                    "ON": "BPU",
                    "InputType": "int16",
                    "OutputType": "int16",
                }
            else:
                warnings.append(f"source attention node absent: {name}")
        if int16_convs:
            overrides.update({name: {"OutputType": "int16"} for name in int16_convs})
            if selection.variant not in ("11l", "v8s", "v8l"):
                calibration.update(calibration_type="max", max_percentile=0.99999)
            compiler.update(jobs=2, optimize_level="O1")
        if overrides:
            model["node_info"] = overrides
    elif selection.variant.startswith("26"):
        calibration.update(
            calibration_type="kl",
            quant_config={"model_config": {"all_node_type": "int8"}},
        )
        compiler.update(
            extra_params={"input_no_padding": True, "output_no_padding": False},
            debug=True,
            optimize_level="O2",
        )
    else:
        # The source S11 YAML's explicit removal names belong to v8. Neither
        # those names nor corrected output removal names belong in a float route.
        inputs["norm_type"] = "data_scale"
        calibration.update(
            calibration_type="default",
            quant_config={"op_config": {"softmax": {"qtype": "int8"}}},
        )
        compiler.update(
            extra_params={"input_no_padding": True, "output_no_padding": False},
            debug=True,
            optimize_level="O2",
        )
    return {
        "model_parameters": model,
        "input_parameters": inputs,
        "calibration_parameters": calibration,
        "compiler_parameters": compiler,
    }, warnings
