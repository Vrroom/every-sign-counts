""" 
Continuous recognition baseline on ISL-Spot. 

An isolated recognition model slides over every caption unit and its window predictions are merged into a gloss sequence, scored by WER and mIoU. 

Run from the repo root as: 
   python -m evaluation.cslr --run_dir $ISL_ROOT/runs/t03_corpus_swin_full_finetune_raw --out_json results/cslr_swin.json
"""
import argparse
import os
import os.path as osp
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm

from config_utils import load_run_config
from evaluation.cslr_wer import MIN_COUNT, STRIDE as WER_STRIDE, SYNONYMS_DB, TAU, evaluate_units, scoring_inputs
from evaluation.dense_gloss import WINDOW_LEN, load_caption_units, segment_key, video_frame_rate, window_starts
from evaluation.isolated_recognition import load_run_module
from helpers import EmptyKeypointSide, write_json_atomic
from data import release_dataset


def run_class_vocab (run_dir) :
    """ Returns (hashes, titles) of the classes of the run in run_dir """
    config = load_run_config(run_dir)
    hashes, titles = release_dataset.class_vocab()
    assert len(hashes) == config.model.params.num_classes, \
        f'(run_class_vocab): the class list has {len(hashes)} hashes, the run has num_classes {config.model.params.num_classes}'
    return hashes, titles


def caption_unit_window_batches (db, mark_inputs, batch_size, max_units=None, caption_units=None) :
    """
    Yields the batches of 16-frame windows that cslr() scores. Every caption unit of db is cut into all its 16-frame windows at stride 1.

    A yield is:

       (caption unit, starts_with_input, batch, starts_without_input)

    Example: caption unit ('065e0e8f', 61, 81) has 20 frames, so its windows start at frames 61, 62, 63, 64, 65. With batch_size = 3:

       ('065e0e8f', 61, 81), [61, 62, 63], [3, 3, 16, 256, 256] float video clips, []
       ('065e0e8f', 61, 81), [64, 65],     [2, 3, 16, 256, 256] float video clips, []

    starts_without_input is always empty for video inputs.
    """
    by_video = defaultdict(list)
    for submission in release_dataset.isl_spot_units(db) :
        by_video[submission['video_hash']].append(submission)

    units_done = 0
    for video_hash, submissions in tqdm(sorted(by_video.items()), desc='cslr videos') :
        if caption_units is not None and video_hash not in {k[0] for k in caption_units} :
            continue
        fps = video_frame_rate(video_hash)
        video_caption_units = tuple(sorted({segment_key(video_hash, s, fps) for s in submissions}, key=lambda k: k[1]))
        if caption_units is not None :
            video_caption_units = tuple(k for k in video_caption_units if k in caption_units)
            if not video_caption_units :
                continue
        for caption_unit, unit_length, unit_rows in load_caption_units(video_hash, video_caption_units, mark_inputs) :
            # cut to start and end frame for this unit.
            starts = window_starts(caption_unit[1], caption_unit[1] + unit_length)
            assert starts, f'(caption_unit_window_batches): unit {caption_unit} has {unit_length} frames, fewer than {WINDOW_LEN}'
            for i in range(0, len(starts), batch_size) :
                starts_with_input, starts_without_input, inputs = [], [], []
                for start in starts[i: i + batch_size] :
                    try :
                        inputs.append(mark_inputs.mark_input(unit_rows, start - caption_unit[1]))
                        starts_with_input.append(start)
                    except EmptyKeypointSide :
                        starts_without_input.append(start)
                batch = torch.stack(inputs) if inputs else None  # (B, ...) one model input per window with input, (B, 3, 16, 256, 256) for video
                yield caption_unit, starts_with_input, batch, starts_without_input
            units_done += 1
            if max_units is not None and units_done == max_units :
                return

def write_cslr_windows (artifacts_dir, windows_by_caption_unit, hashes, top_k) :
    class_index = {h: i for i, h in enumerate(hashes)}
    arrays = {'classes': np.array(hashes)}
    for key, windows in windows_by_caption_unit.items() :
        classes = np.full((len(windows), top_k), -1, dtype=np.int32)
        scores = np.zeros((len(windows), top_k), dtype=np.float16)
        for w, window in enumerate(windows) :
            assert len(window) in (0, top_k), f'(write_cslr_windows): window {w} of {key} has {len(window)} entries, expected 0 or {top_k}'
            for k, entry in enumerate(window) :
                classes[w, k] = class_index[entry['hash']]
                scores[w, k] = entry['score']
        name = f'{key[0]}_{key[1]}_{key[2]}'
        arrays[f'{name}_classes'] = classes
        arrays[f'{name}_scores'] = scores
    os.makedirs(artifacts_dir, exist_ok=True)
    path = osp.join(artifacts_dir, 'cslr_windows.npz')
    np.savez(path, **arrays)
    print(f'(write_cslr_windows): {len(windows_by_caption_unit)} units into {path}')

def cslr_window_scores (model, db, mark_inputs, batch_size=32, max_units=None, caption_units=None) :
    """
    Yields the model's class probabilities for the windows of every caption unit, one batch at a time:

       (caption unit, starts_with_input, scores, starts_without_input)

    starts_with_input lists the first frame of each window in the batch.
    scores[i] holds the [num_classes] probabilities of the window that starts at starts_with_input[i].

    Example, caption unit ('065e0e8f', 61, 81) with batch_size = 3:

       ('065e0e8f', 61, 81), [61, 62, 63], [3, num_classes] scores, []
       ('065e0e8f', 61, 81), [64, 65],     [2, num_classes] scores, []

    starts_without_input can be ignored. 
    """
    device = next(model.parameters()).device
    for caption_unit, starts_with_input, batch, starts_without_input in caption_unit_window_batches(db, mark_inputs, batch_size, max_units, caption_units) :
        scores = None
        if batch is not None :
            scores = model.class_scores_batched(batch.to(device))
        yield caption_unit, starts_with_input, scores, starts_without_input

def cslr (model, db, vocab, mark_inputs, batch_size=32, top_k=5, max_units=None, artifacts_dir=None) :
    """
    The top_k classes of every window of every caption unit in db. score_cslr_windows turns them into WER, mIoU and recall.
    With artifacts_dir set, write_cslr_windows keeps them there as well.

    db is a dense gloss annotation database, vocab is run_class_vocab's (hashes, titles), and mark_inputs turns each
    window into the model's input, as caption_unit_window_batches describes. Stops after max_units units when it is set.

    Example, top_k = 2, one caption unit with three windows, the middle one without a model input:

      {('065e0e8f', 61, 79): [
          [{'hash': 'hA', 'title': 'water', 'score': 0.71}, {'hash': 'hB', 'title': 'rain', 'score': 0.12}],   # window from frame 61
          [],                                                                                                  # window from frame 62: no input, read as background
          [{'hash': 'hA', 'title': 'water', 'score': 0.64}, {'hash': 'hC', 'title': 'river', 'score': 0.20}],  # window from frame 63
      ]}

    Windows are in start order and each list is best first. score is the class probability from cslr_window_scores.
    """
    hashes, titles = vocab

    out = defaultdict(list)
    for caption_unit, starts_with_input, scores, starts_without_input in cslr_window_scores(model, db, mark_inputs, batch_size, max_units) :
        windows = {start: [] for start in starts_without_input}
        if scores is not None :
            top = scores.topk(top_k, dim=1)
            for start, window_classes, window_scores in zip(starts_with_input, top.indices.tolist(), top.values.tolist()) :
                windows[start] = [{'hash': hashes[c], 'title': titles[c], 'score': s} for c, s in zip(window_classes, window_scores)]
        for start in sorted(windows) :
            out[caption_unit].append(windows[start])
    out = dict(out)
    if artifacts_dir is not None :
        write_cslr_windows(artifacts_dir, out, hashes, top_k)
    return out


def units_by_key (records) :
    """
    Returns the per-unit records regrouped by unit:

       {reference: {arm: {unit: record}}}  ->  {'<video>_<start>_<end>': {reference: {arm: record}}}
    """
    out = {}
    for reference, arms in records.items() :
        for arm, by_unit in arms.items() :
            for key, record in by_unit.items() :
                out.setdefault(f'{key[0]}_{key[1]}_{key[2]}', {}).setdefault(reference, {})[arm] = record
    return out


def score_cslr_windows (windows_by_caption_unit, db, hashes, titles) :
    """
    Returns (scores, per-unit records) for the output of cslr(), scored against the marks of db.

    scores is:

       {reference: {arm: {'wer', 'distance', 'target_tokens', 'miou', 'recall', 'units'}}}

    reference says which marks are the target: 'all' marks | 'clip', only the marks bound to a dictionary sign
    arm says whether a synonym of the target sign counts as correct: 'synonyms_off' | 'synonyms_on'

    The paper reports scores['clip']['synonyms_on']. The per-unit records are keyed by '<video>_<start>_<end>'.
    """
    submissions = release_dataset.isl_spot_units(db)
    fps = {h: video_frame_rate(h) for h in {s['video_hash'] for s in submissions}}
    by_caption_unit = {segment_key(s['video_hash'], s, fps[s['video_hash']]): s for s in submissions}
    units = {}
    for caption_unit, windows in windows_by_caption_unit.items() :
        units[caption_unit] = {'windows': windows, 'caption': by_caption_unit[caption_unit]['cap_text'], 'tokens': by_caption_unit[caption_unit]['tokens']}

    class_index, by_title, synonyms = scoring_inputs(hashes, titles, SYNONYMS_DB)
    scores, records = evaluate_units(units, class_index, by_title, synonyms, TAU, MIN_COUNT, WER_STRIDE)
    return scores, units_by_key(records)


if __name__ == "__main__" :
    parser = argparse.ArgumentParser(description='CSLR WER and segment IoU of a recognition run on ISL-Spot: sliding window top-5, then CSLR2 post-processing, edit distance and segment_iou')
    parser.add_argument('--out_json', type=str, required=True,
                        help='JSON to write: WER, mIoU and recall per reference, synonyms off and on, at TAU / MIN_COUNT / STRIDE.')
    parser.add_argument('--run_dir', type=str, required=True,
                        help='A recognition run with config.yaml and checkpoints/last.safetensors, e.g. $ISL_ROOT/runs/t03_corpus_swin_full_finetune_raw.')
    parser.add_argument('--batch_size', type=int, default=32, help='Windows per model call. Default: 32.')
    parser.add_argument('--max_units', type=int, default=None, help='Score only the first N units. Default: all.')
    args = parser.parse_args()

    torch.set_float32_matmul_precision('medium')
    run_dir = args.run_dir
    db = release_dataset.ANNOTATIONS_DB
    model, _ = load_run_module(run_dir, load_run_config(run_dir))
    model = model.eval().cuda()
    vocab = run_class_vocab(run_dir)
    hashes, titles = vocab
    from evaluation.islr_islspot import VideoMarkInputs  # islr_islspot imports this module, so the import waits until __main__
    out = cslr(model, db, vocab, VideoMarkInputs(), batch_size=args.batch_size, max_units=args.max_units)
    for caption_unit, windows in out.items() :
        print(f'(main): {caption_unit}', ' '.join(window[0]['title'] if window else '-' for window in windows))

    scores, _ = score_cslr_windows(out, db, hashes, titles)
    results = {
        'run_dir': run_dir,
        'units': len(out),
        'setting': {'tau': TAU, 'min_count': MIN_COUNT, 'stride': WER_STRIDE},
        'wer': scores,
    }
    for reference, arms in results['wer'].items() :
        for arm, r in arms.items() :
            print(f'(main): reference {reference:<4} {arm:<12} WER {r["wer"]:.3f} ({r["distance"]:.0f}/{r["target_tokens"]}) mIoU {r["miou"]:.3f} recall {r["recall"]:.3f} over {r["units"]} units')
    os.makedirs(osp.dirname(osp.abspath(args.out_json)), exist_ok=True)
    write_json_atomic(args.out_json, results)
    print(f'(main): wrote {args.out_json}')
