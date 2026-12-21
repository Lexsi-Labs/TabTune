# SPDX-License-Identifier: Apache-2.0
# Copyright 2022 Noah Hollmann, Samuel Müller, Katharina Eggensperger, Frank Hutter.
# Copyright (c) 2025-2026, the FirePFN authors (modifications).
#
# Ensemble members as in TabPFN v1 (https://github.com/PriorLabs/TabPFN, 2022 release,
# tabpfn/scripts/transformer_prediction_interface.py; Apache License 2.0): every member sees a
# circular class shift of the labels and a circular shift of the feature columns. Modified by the
# FirePFN authors: refactored into standalone functions, added circular shifts of the context rows,
# explicit RNG.
"""Ensemble members: (class shift, feature shift, context-row shift) per member."""
import itertools
import random

import torch


def make_ensemble_configurations(n_features: int, n_classes: int, n_context: int, n_members: int,
                                 feature_shift: bool, row_shift: bool, seed: int):
    """(class_shift, feature_shift, row_shift) for each of ``n_members`` members."""
    gen = torch.Generator().manual_seed(seed)
    # Each axis's candidates are capped at n_members: no more distinct values per axis can be used
    # after the truncation below, and it keeps the product cheap for wide/long tables.
    feature_shifts = torch.randperm(n_features, generator=gen)[:n_members] if feature_shift else [0]
    class_shifts = torch.randperm(n_classes, generator=gen)[:n_members]
    row_shifts = torch.randperm(n_context, generator=gen)[:n_members] if row_shift else [0]
    # Same draw order as the original implementation: features, classes, rows.
    configs = list(itertools.product(class_shifts, feature_shifts, row_shifts))
    random.Random(seed).shuffle(configs)
    return configs[:n_members]


def apply_ensemble_member(xs: torch.Tensor, ys: torch.Tensor, config, n_context: int, n_classes: int):
    """One member's input. xs: (T, B, H) with the first n_context rows the context, ys:
    (n_context, B). Only context rows are reordered by the row shift."""
    class_shift, feature_shift, row_shift = config
    xs_ = xs.clone()
    ys_ = ((ys.clone() + class_shift) % n_classes).float()
    xs_ = torch.cat([xs_[..., feature_shift:], xs_[..., :feature_shift]], dim=-1)
    if row_shift:
        ctx = xs_[:n_context]
        ctx = torch.cat([ctx[row_shift:], ctx[:row_shift]], dim=0)
        xs_ = torch.cat([ctx, xs_[n_context:]], dim=0)
        ys_ = torch.cat([ys_[row_shift:], ys_[:row_shift]], dim=0)
    return xs_, ys_
