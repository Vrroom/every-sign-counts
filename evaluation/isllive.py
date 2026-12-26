""" ISL-Live recognition: every ISL-Live video is classified by a vote over its stride-1 windows, scored over all videos and per signer

Run from the repo root as: python -m evaluation.isllive --task recognition --run_dir $ISL_ROOT/runs/t03_corpus_swin_full_finetune_raw --out_json results/isllive_swin.json
"""

import argparse
import json
import os
import os.path as osp

import numpy as np
import torch
from tqdm import tqdm

from config_utils import load_run_config
from evaluation.cslr import run_class_vocab
from evaluation.dense_gloss import WINDOW_LEN
from evaluation.islr_islspot import raw_and_synonym_top_k_metrics, synonym_groups, top_entries, top_k_with_synonyms
from evaluation.isolated_recognition import load_run_module
from data import release_dataset
from data.video_loading import video_to_frame_tensor

VOTES_PER_WINDOW = 5  # each window adds its top 5 class probabilities to the video's class sums

class IslLiveVideoInputs :
    """ Model inputs for an ISL-Live video: the whole frame padded to a square, resized to 256 px, subsampled to 25 fps """

    def video_rows (self, video_hash) :
        """ Returns the video's [N, 3, 256, 256] uint8 frames. video_hash is the video's path under the dataset folder """
        return video_to_frame_tensor(release_dataset.dataset_path(video_hash))

    def num_rows (self, video_rows) :
        return video_rows.shape[0]

    def window_input (self, video_rows, window_start) :
        """ Returns the [3, 16, 256, 256] float window that starts at frame window_start """
        return video_rows[window_start: window_start + WINDOW_LEN].permute(1, 0, 2, 3).float()

def window_vote_scores (window_class_scores, votes_per_window=VOTES_PER_WINDOW) :
    """
    Example, C = 4, votes_per_window = 2:

    window_class_scores = [[0.5, 0.3, 0.1, 0.1],     # window 0 votes 0.5 for class 0 and 0.3 for class 1
                           [0.2, 0.6, 0.1, 0.1]]     # window 1 votes 0.6 for class 1 and 0.2 for class 0

    Returns: [0.7, 0.9, 0.0, 0.0], the (C,) sums of the votes, so class 1 ranks first.
    """
    top = window_class_scores.topk(votes_per_window, dim=1)  # (W, votes_per_window)
    sums = torch.zeros(window_class_scores.shape[1])  # (C,)
    return sums.scatter_add(0, top.indices.flatten(), top.values.flatten())

def video_window_class_scores (model, video_rows, video_inputs, batch_size) :
    """ (W, C) class_scores_batched of every stride-1 16-frame window of one video, W = rows - 15, at least 1 """
    device = next(model.parameters()).device
    num_windows = max(1, video_inputs.num_rows(video_rows) - WINDOW_LEN + 1)
    scores = []
    for first in range(0, num_windows, batch_size) :
        inputs = []
        for window_start in range(first, min(first + batch_size, num_windows)) :
            inputs.append(video_inputs.window_input(video_rows, window_start))
        scores.append(model.class_scores_batched(torch.stack(inputs).to(device)))  # (B, C)
    return torch.cat(scores)

def recognition_metrics_by_identity (scores, labels, identities, class_to_group, groups, top_k) :
    """ raw_and_synonym_top_k_metrics over all videos under plain keys, then over each identity's videos with the identity as a prefix (author1_top1, ...) """
    metrics = {'num_videos': len(labels), **raw_and_synonym_top_k_metrics(scores, labels, class_to_group, groups, top_k)}
    for identity in sorted(set(identities)) :
        rows = torch.tensor([i for i, who in enumerate(identities) if who == identity])
        identity_metrics = {'num_videos': len(rows), **raw_and_synonym_top_k_metrics(scores[rows], labels[rows], class_to_group, groups, top_k)}
        metrics.update({f'{identity}_{key}': value for key, value in identity_metrics.items()})
    return metrics

@torch.no_grad()
def write_isllive_scores (artifacts_dir, scores, labels, hashes, per_video) :
    """
    Writes <artifacts_dir>/isllive_scores.npz, V videos by C classes:

       scores (V, C) float16, the vote sums of every video
       labels (V,) int32, the class index of each video's sign
       classes (C,), the hashes in column order
       video_hash, sign_hash, identity, num_windows (V,)
    """
    assert scores.shape == (len(per_video), len(hashes)) and labels.shape == (len(per_video),), \
        f'(write_isllive_scores): scores {tuple(scores.shape)} and labels {tuple(labels.shape)} do not fit {len(per_video)} videos and {len(hashes)} classes'
    os.makedirs(artifacts_dir, exist_ok=True)
    path = osp.join(artifacts_dir, 'isllive_scores.npz')
    np.savez(path,
             scores=scores.cpu().to(torch.float16).numpy(),
             labels=labels.cpu().numpy().astype(np.int32),
             classes=np.array(hashes),
             video_hash=np.array([v['video_hash'] for v in per_video]),
             sign_hash=np.array([v['sign_hash'] for v in per_video]),
             identity=np.array([v['identity'] for v in per_video]),
             num_windows=np.array([v['num_windows'] for v in per_video], dtype=np.int32))
    print(f'(write_isllive_scores): {len(per_video)} videos x {len(hashes)} classes into {path}')

def isl_live_recognition (model, db, hashes, video_inputs, batch_size=32, top_k=[1, 5], max_videos=None, artifacts_dir=None) :
    """
    Classifies every ISL-Live video by a vote over its 16-frame windows.

    Returns (metrics, per_video):

       metrics: top-k accuracy over all videos and per identity
       per_video: [{'video_hash', 'sign_hash', 'identity', 'num_windows', 'top', 'top_synonyms'}]
    """
    synonym_classes = release_dataset.synonym_classes(db)

    class_index = {h: i for i, h in enumerate(hashes)}
    class_to_group, groups = synonym_groups(synonym_classes, class_index)  # (C,), G

    video_scores, labels, identities, per_video = [], [], [], []
    for video_hash, sign_hash, identity in tqdm(release_dataset.isl_live_videos(db)[:max_videos], desc='isl-live videos') :
        video_rows = video_inputs.video_rows(video_hash)
        window_scores = video_window_class_scores(model, video_rows, video_inputs, batch_size)  # (W, C)
        scores = window_vote_scores(window_scores)[None]  # (1, C)

        top = scores.topk(max(top_k), dim=1)
        top_synonyms = top_k_with_synonyms(scores, synonym_classes, class_index, max(top_k))
        per_video.append({'video_hash': video_hash, 'sign_hash': sign_hash, 'identity': identity, 'num_windows': window_scores.shape[0],
                          'top': top_entries(top, hashes)[0], 'top_synonyms': top_entries(top_synonyms, hashes)[0]})
        video_scores.append(scores)
        labels.append(class_index[sign_hash])
        identities.append(identity)

    scores, labels = torch.cat(video_scores), torch.tensor(labels)  # (V, C), (V,)
    if artifacts_dir is not None :
        write_isllive_scores(artifacts_dir, scores, labels, hashes, per_video)
    return recognition_metrics_by_identity(scores, labels, identities, class_to_group, groups, top_k), per_video

if __name__ == "__main__" :
    parser = argparse.ArgumentParser(description='ISL-Live recognition over the videos of the isl_live table')
    parser.add_argument('--task', type=str, required=True, choices=['recognition'],
                        help='recognition classifies each video with a recognition run. It is the one task of this command.')
    parser.add_argument('--run_dir', type=str, required=True,
                        help='A recognition run with config.yaml and checkpoints/last.safetensors, e.g. $ISL_ROOT/runs/t03_corpus_swin_full_finetune_raw.')
    parser.add_argument('--batch_size', type=int, default=32, help='Windows per model call. Default: 32.')
    parser.add_argument('--max_videos', type=int, default=None,
                        help='Score only the first max_videos videos by path. Default: all.')
    parser.add_argument('--out_json', type=str, required=True,
                        help='Where to write the metrics and the per-video results JSON.')
    args = parser.parse_args()

    torch.set_float32_matmul_precision('medium')
    model, _ = load_run_module(args.run_dir, load_run_config(args.run_dir))
    model = model.eval().cuda()
    hashes, _ = run_class_vocab(args.run_dir)
    metrics, per_video = isl_live_recognition(model, release_dataset.ANNOTATIONS_DB, hashes, IslLiveVideoInputs(),
                                              batch_size=args.batch_size, max_videos=args.max_videos)
    print('(main):', {key: round(value, 3) for key, value in metrics.items()})

    os.makedirs(osp.dirname(osp.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, 'w') as fp :
        json.dump({'metrics': metrics, 'videos': per_video}, fp, indent=1)
    print(f'(main): wrote {args.out_json}')
