# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Resolve the model's Open Images class order to stable Google label IDs."""
import csv
import hashlib
import io


def class_ids(descriptions, model_labels):
    """Read the boxable V5 names used by the OIV7 checkpoints, in model order."""
    data = descriptions.read_bytes()
    if hashlib.sha256(data).hexdigest() != "2fa47fb1b87e71c90b9fbee2dc1184eb8c59601bb811ea4424b200653cedff8e":
        raise ValueError("Expected Google's original v5/class-descriptions-boxable.csv")
    return resolve_ids(csv.reader(io.StringIO(data.decode("utf-8"))), model_labels)


def resolve_ids(rows, model_labels):
    by_name = {name: mid for mid, name in rows}
    if (len(model_labels) != 601 or len(by_name) != 601 or
            len(set(by_name.values())) != 601 or set(model_labels) != set(by_name)):
        raise ValueError("Expected a bijection between 601 labels and Google IDs")
    return [by_name[name] for name in model_labels]
