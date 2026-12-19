# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Compact accumulator for the Open Images flat AP scoring protocol."""

import numpy as np


class OpenImagesAPAccumulator:
    """Accumulate the three published box AP metrics without per-image curves."""

    def __init__(self, names, capacity):
        if not isinstance(capacity, int) or capacity <= 0:
            raise ValueError("Expected a positive detection capacity")
        if not 0 < len(names) <= 601 or set(names) != set(range(len(names))):
            raise ValueError("Expected contiguous Open Images class indices")
        self.names = names
        self.capacity = capacity
        self.tp = np.empty((capacity, 10), dtype=np.bool_)
        self.conf = np.empty(capacity, dtype=np.float32)
        self.cls = np.empty(capacity, dtype=np.int16)
        self.targets = np.zeros(len(names), dtype=np.int64)
        self.size = 0
        self.box = None

    def update_stats(self, stat):
        """Append the validated per-image matches in original capture order."""
        try:
            tp, confidence, classes, targets = (
                np.asarray(stat[k]) for k in ("tp", "conf", "pred_cls", "target_cls")
            )
        except KeyError as exc:
            raise ValueError("Missing Open Images statistics field") from exc

        if (confidence.ndim != 1 or confidence.dtype != np.float32
                or not np.isfinite(confidence).all()
                or (confidence < 0).any() or (confidence > 1).any()):
            raise ValueError("Expected finite float32 confidence scores in [0, 1]")
        count = len(confidence)
        end = self.size + count
        if count > 300 or end > self.capacity:
            raise ValueError("Open Images detection capacity exceeded")
        if tp.shape != (count, 10) or tp.dtype != np.bool_:
            raise ValueError("Expected ten boolean IoU matches per detection")
        for labels, shape in ((classes, (count,)), (targets, (targets.size,))):
            if (labels.shape != shape or not np.issubdtype(labels.dtype, np.integer)
                    or (labels < 0).any() or (labels >= len(self.names)).any()):
                raise ValueError("Invalid Open Images class indices")

        self.tp[self.size:end] = tp
        self.conf[self.size:end] = confidence
        self.cls[self.size:end] = classes
        self.targets += np.bincount(targets.astype(np.int64), minlength=len(self.names))
        self.size = end

    def process(self):
        """Use Ultralytics' AP integration with exactly its confidence ordering."""
        from ultralytics.utils.metrics import Metric, compute_ap

        # ap_per_class uses a global default argsort before selecting classes.
        # Equal confidence scores need that same ordering, including classes
        # without labels. Sorting each class alone can change AP on ties.
        order = np.argsort(-self.conf[:self.size])
        sorted_classes = self.cls[:self.size][order]
        unique_classes = np.flatnonzero(self.targets)
        ap = np.zeros((len(unique_classes), 10), dtype=np.float64)
        for row, label in enumerate(unique_classes):
            indices = order[sorted_classes == label]
            if not len(indices):
                continue
            for threshold in range(10):
                matches = self.tp[indices, threshold]
                true_positives = matches.cumsum(dtype=np.int64)
                false_positives = (1 - matches).cumsum(dtype=np.int64)
                recall = true_positives / (self.targets[label] + 1e-16)
                precision = true_positives / (true_positives + false_positives)
                del matches, true_positives, false_positives
                ap[row, threshold] = compute_ap(recall, precision)[0]
                del recall, precision

        self.box = Metric()
        self.box.nc = len(self.names)
        self.box.all_ap = ap
        self.box.ap_class_index = unique_classes.astype(int)
