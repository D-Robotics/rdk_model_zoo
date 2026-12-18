# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Run from the repository root with python -m."""
from .export_yolo26_detect_bpu import bpu_detect_forward
from .objects365_export import main

WEIGHTS = {
    "yolo26l-objv1-150.pt": "9979d8da65b081857af3a049fb3dc40dc66a341e03a99700433400aa9be17800",
    "yolo26m-objv1-150.pt": "e16bb4be917b36071d2b6bccb348887db0f3141fc837a3ee945256100fad9065",
    "yolo26n-objv1-150.pt": "fab6114e4c91cac560c849ac732c0756e0575c9195e2a7fedfa4a8d92c6253b3",
    "yolo26s-objv1-150.pt": "9d879c1bf2f79703d0b6175220fb113c6d8b700d61d30fcf4e37a664911933f0",
    "yolo26x-objv1-150.pt": "edb117f1698c6f7b0b2c0a2ca51e2ba6ddb47445cfb930283e04a915ce5d9eed"
}


if __name__ == '__main__':
    main('detect', WEIGHTS, bpu_detect_forward)
