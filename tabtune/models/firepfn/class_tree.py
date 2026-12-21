# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Balanced class tree for problems with more classes than the model's decoder has outputs.

A node with at most ``max_classes`` classes is a leaf (its labels are the class indices within the
node). Any other node splits its classes into ``min(ceil(K / max_classes), max_classes)``
consecutive groups of (almost) equal size and predicts the group; it has one child per group.
``FirePFNClassifier`` (many_class_strategy="tree") fits one model state per node on the rows of the
node's classes and multiplies the branch probabilities along the path from the root to a class.
The grouping follows TabICL's hierarchical classification (as in Inpriora).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterator, List, Optional, Tuple

import numpy as np


@dataclass
class Node:
    classes: List[int]                              # class ids of the node (consecutive, sorted)
    groups: Optional[List[List[int]]] = None        # internal node: the classes of each child
    children: List["Node"] = field(default_factory=list)
    state: Any = None                               # fitted model state of the node

    @property
    def is_leaf(self) -> bool:
        return self.groups is None

    @property
    def n_outputs(self) -> int:
        return len(self.classes) if self.is_leaf else len(self.groups)


def balanced_groups(classes: List[int], max_classes: int) -> List[List[int]]:
    """``min(ceil(K / max_classes), max_classes)`` consecutive groups of (almost) equal size."""
    k = len(classes)
    g = min(math.ceil(k / max_classes), max_classes)
    out, pos, left_classes, left_groups = [], 0, k, g
    for _ in range(g):
        size = math.ceil(left_classes / left_groups)
        out.append(classes[pos:pos + size])
        pos += size
        left_classes -= size
        left_groups -= 1
    return out


def build_tree(classes: List[int], max_classes: int) -> Node:
    node = Node(classes=list(classes))
    if len(classes) > max_classes:
        node.groups = balanced_groups(node.classes, max_classes)
        node.children = [build_tree(g, max_classes) for g in node.groups]
    return node


def node_data(root: Node, y: np.ndarray) -> Iterator[Tuple[Node, np.ndarray, np.ndarray]]:
    """Yield (node, row indices of the node's classes, the node's labels of those rows), parents
    before children. Internal nodes are labelled with the group index, leaves with the class index
    within the node; rows keep their original order."""
    n_classes = int(y.max()) + 1

    def rec(node: Node, idx: np.ndarray):
        lut = np.full(n_classes, -1, dtype=np.int64)
        if node.is_leaf:
            lut[node.classes] = np.arange(len(node.classes))
        else:
            for gi, g in enumerate(node.groups):
                lut[g] = gi
        yield node, idx, lut[y[idx]]
        if not node.is_leaf:
            for g, child in zip(node.groups, node.children):
                yield from rec(child, idx[np.isin(y[idx], g)])

    yield from rec(root, np.arange(len(y)))
