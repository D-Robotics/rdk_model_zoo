# XFeat attribution

[XFeat: Accelerated Features for Lightweight Image Matching](https://arxiv.org/abs/2404.19174), Guilherme Potje, Felipe Cadar, André Araujo, Renato Martins and Erickson R. Nascimento, CVPR 2024.

[VerLab accelerated_features](https://github.com/verlab/accelerated_features/tree/e92685f57f8318b18725c5c8c0bd28c7fe188d9a) is distributed under [Apache-2.0](https://github.com/verlab/accelerated_features/blob/e92685f57f8318b18725c5c8c0bd28c7fe188d9a/LICENSE). Preserve applicable notices and the license when redistributing derived artifacts.

| Upstream path | SHA-256 |
| --- | --- |
| `weights/xfeat.pt` | `0f5187fd7bedd26c7fe6acc9685444493a165a35ecc087b33c2db3627f3ea10b` |
| `modules/model.py` | `d9a665f18fcea5eaf3e278925e1a92103afcba9051e05b2334f3daa29f411964` |

This integration adapts the forward pass to static spatial dimensions, moves grayscale instance normalization to the host, replaces patch unfolding with a fixed convolution and implements sparse decoding and matching on CPU. It excludes the fine matcher MLP. No upstream checkpoint or evaluation dataset is bundled.
