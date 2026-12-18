# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Run from the repository root with python -m."""
from .export_yolo26_seg_bpu import bpu_segment_forward
from .objects365_export import main

WEIGHTS = {
    "yolo26l-objv1-seg.pt": "108aa0a5b93ebf81e9de022bf28b65a5fba360044bed5e14f9352306a8dafac6",
    "yolo26m-objv1-seg.pt": "ea190cec15d1425fc695ae6f8b911c55ccf0268a4f48d36fd9422b334f2192a2",
    "yolo26n-objv1-seg.pt": "796a3685acde137f9270f3d3af65c8bf8b12c5389d195c8ce4524b4fd8d23a98",
    "yolo26s-objv1-seg.pt": "de0f73b0338e9cffbf7e4a505a0d715230192b7229db7a67e520564e92e041ef",
    "yolo26x-objv1-seg.pt": "5f2332b3a294411b6280f2ce44d0d98b888d9ec6e80ca7e9c6e70d487f0a58bd"
}


if __name__ == '__main__':
    main('seg', WEIGHTS, bpu_segment_forward)
