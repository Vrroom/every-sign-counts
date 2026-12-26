"""Isolated sign language recognition: top-k accuracy and per-class top-k accuracy over class scores, and the loader of a
released recognition run.
"""
import os.path as osp

import numpy as np
import torch
from safetensors import safe_open
from sklearn.metrics import top_k_accuracy_score
from safetensors.torch import load_file


def top_k_accuracy (scores, labels, k) :
    """
    Fraction of rows of scores [N, C] whose label is among the k highest entries, through
    sklearn.metrics.top_k_accuracy_score over all C classes
    """
    assert scores.dim() == 2 and labels.shape == (scores.shape[0],), \
        f'(top_k_accuracy): expected scores [N, C] and labels [N], got {tuple(scores.shape)} and {tuple(labels.shape)}'
    assert 1 <= k <= scores.shape[1], f'(top_k_accuracy): k={k} outside 1..{scores.shape[1]}'
    return float(top_k_accuracy_score(labels.numpy(), scores.numpy(), k=k, labels=np.arange(scores.shape[1])))


def per_class_top_k_accuracy (scores, labels, k) :
    """
    Per-class accuracy: compute the top-k accuracy for each class separately, then average
    over the classes present. Effect is that each class gets equal weight in the final score.

    Example, N=4 clips, C=3 classes, k=1:
        scores = [[0.7, 0.2, 0.1],
                  [0.6, 0.3, 0.1],
                  [0.5, 0.4, 0.1],
                  [0.6, 0.3, 0.1]]
        labels = [0, 0, 0, 1]
    Class 0: 3 of its 3 rows rank it first, 1.0. Class 1: 0 of its 1 row, 0.0. Class 2 has
    no row and is skipped. Result (0.5, 2). The per-instance top-1 would be 3/4 = 0.75.

    This is the per-class accuracy of BSL-1K (Albanie et al., ECCV 2020, arXiv 2007.12131,
    Sec. 5 "Evaluation metrics": "the average over the sign categories present in the test set").

    Returns (the mean over the classes present in labels, how many classes that is).
    """
    assert scores.dim() == 2 and labels.shape == (scores.shape[0],), \
        f'(per_class_top_k_accuracy): expected scores [N, C] and labels [N], got {tuple(scores.shape)} and {tuple(labels.shape)}'
    present = torch.unique(labels)
    per_class = [top_k_accuracy(scores[labels == c], labels[labels == c], k) for c in present.tolist()]
    return float(np.mean(per_class)), len(per_class)


def load_run_module (run_dir, config) :
    from config_utils import instantiate_from_config
    module = instantiate_from_config(config.model)
    weights_path = osp.join(run_dir, 'checkpoints', 'last.safetensors')
    assert osp.isfile(weights_path), f'(load_run_module): {weights_path} is not a file'
    with safe_open(weights_path, 'pt') as fp :
        global_step = int(fp.metadata()['global_step'])
    assert global_step == config.training.max_steps, \
        f'(load_run_module): {weights_path} is at step {global_step}, the run stops at max_steps={config.training.max_steps}'
    module.load_state_dict(load_file(weights_path))
    print(f'(load_run_module): loaded {weights_path} at step {global_step}')
    return module, global_step
