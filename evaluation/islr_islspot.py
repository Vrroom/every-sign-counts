""" Take ISL-Spot and for each mark that is bound to a dictionary sign, classify it and then check accuracy

Run from the repo root as: python -m evaluation.islr_islspot --run_dir $ISL_ROOT/runs/t03_corpus_swin_full_finetune_raw --out_json results/islr_islspot_swin.json
"""

import argparse
import os
import os.path as osp
from collections import defaultdict, namedtuple

import numpy as np
import torch
from tqdm import tqdm

from config_utils import load_run_config
from evaluation.cslr import run_class_vocab
from evaluation.dense_gloss import FRAME_SIZE, TOKEN_HALF_SPAN, WINDOW_LEN, load_caption_units, \
    map_target_clips_segments_to_source_hash, caption_unit_key, video_frame_rate, window_starts
from evaluation.isolated_recognition import load_run_module, per_class_top_k_accuracy, top_k_accuracy
from evaluation.retrieval import reference_to_tensor
from helpers import EmptyKeypointSide, write_json_atomic
from data import release_dataset

# the two fields torch.topk returns, so callers read .values and .indices either way
TopK = namedtuple('TopK', ['values', 'indices'])  

def window_rows (start, length, window_len=WINDOW_LEN) :
    """ The window_len row indices start, start + 1, ... of a length-row unit, the first or last row repeated where the span runs off either end """
    assert start < length and start + window_len > 0, \
        f'(window_rows): span [{start}, {start + window_len}) does not overlap the {length} rows'
    return torch.arange(start, start + window_len).clamp(0, length - 1)

def pad_window_tensor (frames, start, window_len=WINDOW_LEN) :
    """[window_len, 3, H, W] frames[start: start + window_len] of a [L, 3, H, W] tensor, repeating the first or last frame where the span runs off either end."""
    assert isinstance(frames, torch.Tensor), f'(pad_window_tensor): expected torch.Tensor, got {type(frames)}'
    assert frames.dim() == 4 and frames.shape[1] == 3, f'(pad_window_tensor): expected [L, 3, H, W], got {tuple(frames.shape)}'
    return frames[window_rows(start, frames.shape[0], window_len)]

class VideoMarkInputs :
    """ Turns a caption unit's frames into video model inputs, one [3, 16, H, W] float window per mark """
    frame_size = FRAME_SIZE

    def unit_rows (self, key, unit_frames) :
        """ The unit as a [L, 3, H, W] uint8 tensor, from its list of [H, W, 3] uint8 RGB frames """
        return torch.from_numpy(np.stack(unit_frames)).permute(0, 3, 1, 2)

    def row_count (self, unit_rows) :
        """ L of the [L, 3, H, W] unit_rows """
        return unit_rows.shape[0]

    def mark_input (self, unit_rows, first_row) :
        """ The [3, 16, H, W] float window of unit_rows from first_row, edge frames repeated """
        return pad_window_tensor(unit_rows, first_row).permute(1, 0, 2, 3).float()

    def reference_model_input (self, path, sign_id, store, sublocalization) :
        """ The [3, 16, 256, 256] float clip of one reference, loaded by reference_to_tensor; sign_id and store are not needed """
        return reference_to_tensor(path, WINDOW_LEN, sublocalization)[0]

def drop_marks_outside_classes (annotations, class_index) :
    """
    Example: 

    annotations = {
      ('065e0e8f', 61, 495): {          # one caption unit of one video
          'hashA': [65, 141],           # sign A marked twice in this unit
          'hashB': [116],
          'hashX': [122, 129],          # sign X is not one of the run's classes
      },
      ('065e0e8f', 495, 900): {
          'hashX': [610],               # this unit marks only the unknown sign
      },
    }
    
    class_index = {'hashA': 0, 'hashB': 1, 'hashC': 2}

    Returns: annotations without the signs missing from class_index, how many marks that dropped.

    So hashX will be dropped
    """
    kept, dropped = {}, 0
    for key, signs in annotations.items() :
        kept[key] = {}
        for sign_hash, frames in signs.items() :
            if sign_hash in class_index :
                kept[key][sign_hash] = frames
            else :
                dropped += len(frames)
    return kept, dropped

def synonym_groups (synonym_classes, class_index) :
    """
    Example: 

    class_index = {'h0': 0, 'h1': 1, 'h9': 2, 'h3': 3, 'h2': 4}
    synonym_classes = [['h0', 'h1'], ['h2'], ['h3', 'h9']]

    Returns: 

    class_to_group = [0, 0, 2, 2, 1], groups = 3 

    class_to_group is a LongTensor (C,) giving each class its synonym class
    """
    c = len(class_index)
    class_to_group = torch.full((c,), -1, dtype=torch.long)  # (C,)
    groups, assigned = 0, 0
    for synonym_class in synonym_classes :
        members = [class_index[h] for h in synonym_class if h in class_index]
        if members :
            class_to_group[members] = groups
            groups += 1
            assigned += len(members)
    assert (class_to_group >= 0).all() and assigned == c, \
        f'(synonym_groups): {int((class_to_group < 0).sum())} classes in no synonym class, {assigned - c} extra assignments'
    return class_to_group, groups

def synonym_group_scores (scores, class_to_group, groups) :
    """ (N, G) score of every synonym class, the sum of its members' scores in scores (N, C) """
    group_of = class_to_group.to(scores.device).expand(scores.shape[0], -1)  # (N, C)
    return torch.zeros(scores.shape[0], groups, device=scores.device).scatter_add(1, group_of, scores)

def top_k_with_synonyms (unit_scores, synonym_classes, class_index, k) :
    """
    Computes top k, considering synonym_classes as equivalence classes

    unit_scores    : Tensor - (N, C)
    synonym_classes: List of list of hashes

    Example, C=4, synonym classes {0, 1}, {2}, {3}, k=2:
        unit_scores = [[0.1, 0.3, 0.35, 0.25]]
        sums: {0, 1} -> 0.4 (best member 1), {2} -> 0.35, {3} -> 0.25
        result: values [[0.4, 0.35]], indices [[1, 2]]

    Returns TopK(values (N, k), indices (N, k)) like unit_scores.topk(k, dim=1), values being sums and indices representatives.
    """
    assert isinstance(unit_scores, torch.Tensor) and unit_scores.dim() == 2 and unit_scores.shape[1] == len(class_index), \
        f'(top_k_with_synonyms): expected scores [N, {len(class_index)}], got {tuple(unit_scores.shape)}'
    n, c = unit_scores.shape
    device = unit_scores.device

    class_to_group, groups = synonym_groups(synonym_classes, class_index)
    class_to_group = class_to_group.to(device)  # (C,)

    group_of = class_to_group.expand(n, c)  # (N, C)
    group_scores = synonym_group_scores(unit_scores, class_to_group, groups)                                                   # (N, G)
    group_max    = torch.zeros(n, groups, device=device).scatter_reduce(1, group_of, unit_scores, 'amax', include_self=False)  # (N, G)
    is_best = unit_scores == group_max.gather(1, group_of)  # (N, C) true where a class tops its synonym class
    candidates = torch.where(is_best, torch.arange(c, device=device).expand(n, c), c)  # (N, C)
    representative = torch.full((n, groups), c, device=device).scatter_reduce(1, group_of, candidates, 'amin')  # (N, G) lowest index among ties

    top = group_scores.topk(k, dim=1)  # (N, k)
    return TopK(top.values, representative.gather(1, top.indices))

def top_entries (top, hashes) :
    """ One list per mark of {'hash', 'score'} dicts, from a TopK's (N, k) indices and values """
    entries = []
    for mark_classes, mark_scores in zip(top.indices.tolist(), top.values.tolist()) :
        entries.append([{'hash': hashes[c], 'score': s} for c, s in zip(mark_classes, mark_scores)])
    return entries

def unit_mark_batches (db, class_index, mark_inputs, batch_size, max_units=None) :
    """ Yields (key, marks, batch, skipped_marks) per batch of a caption unit's bound marks, over the first max_units units in sorted order.

    key is the caption unit (video_hash, start, end), marks the batch's [(sign_id, frame)] and batch the (B, ...) inputs mark_inputs makes for them.

    A mark whose mark_input raises EmptyKeypointSide goes to skipped_marks instead, and batch is None when no mark of it was built.

    Marks whose sign is not in class_index are dropped.

    A mark_inputs whose frame_size is None reads its own rows from the unit key, so no frames are decoded for it.
    """
    # {(video_hash, start, end): {sign_hash: [frames]}}
    annotations = map_target_clips_segments_to_source_hash(db)
    annotations, skipped = drop_marks_outside_classes(annotations, class_index)

    print(f'(unit_mark_batches): skipped {skipped} marks whose sign is not one of the {len(class_index)} classes')

    by_video = defaultdict(list)
    for key in sorted(key for key, signs in annotations.items() if signs)[:max_units] :
        by_video[key[0]].append(key)

    for video_hash, keys in tqdm(sorted(by_video.items()), desc='unit videos') :
        keys = tuple(sorted(keys, key=lambda k: k[1]))

        for key, unit_length, unit_rows in load_caption_units(video_hash, keys, mark_inputs) :
            # cut to start and end frame for this unit.
            starts = window_starts(key[1], key[1] + unit_length)
            assert starts, f'(unit_mark_batches): unit {key} has {unit_length} frames, fewer than {WINDOW_LEN}'

            marks = [(sign_id, frame) for sign_id, frames in annotations[key].items() for frame in frames]

            for i in range(0, len(marks), batch_size) :
                # make batch from marked instants
                built_marks, inputs, skipped_marks = [], [], []
                for sign_id, frame in marks[i: i + batch_size] :
                    try :
                        inputs.append(mark_inputs.mark_input(unit_rows, frame - TOKEN_HALF_SPAN - key[1]))
                        built_marks.append((sign_id, frame))
                    except EmptyKeypointSide :
                        skipped_marks.append((sign_id, frame))
                batch = torch.stack(inputs) if inputs else None  # (B, ...) one model input per built mark, (B, 3, 16, 256, 256) for video
                yield key, built_marks, batch, skipped_marks

def write_islspot_scores (artifacts_dir, scores, labels, hashes, rows) :
    """
    Writes <artifacts_dir>/islspot_scores.npz, N marks by C classes:

       scores (N, C) float16, the class probabilities of every mark
       labels (N,) int32, the class index of each mark's sign
       classes (C,), the hashes in column order
       video, start, end (N,), the caption unit of each mark
       sign (N,), the hash of each mark's sign
       frame (N,), the frame of each mark
    """
    assert scores.shape == (len(rows), len(hashes)) and labels.shape == (len(rows),), \
        f'(write_islspot_scores): scores {tuple(scores.shape)} and labels {tuple(labels.shape)} do not fit {len(rows)} rows and {len(hashes)} classes'
    os.makedirs(artifacts_dir, exist_ok=True)
    path = osp.join(artifacts_dir, 'islspot_scores.npz')
    np.savez(path,
             scores=scores.cpu().to(torch.float16).numpy(),
             labels=labels.cpu().numpy().astype(np.int32),
             classes=np.array(hashes),
             video=np.array([key[0] for key, _, _ in rows]),
             start=np.array([key[1] for key, _, _ in rows], dtype=np.int32),
             end=np.array([key[2] for key, _, _ in rows], dtype=np.int32),
             sign=np.array([sign for _, sign, _ in rows]),
             frame=np.array([frame for _, _, frame in rows], dtype=np.int32))
    print(f'(write_islspot_scores): {len(rows)} marks x {len(hashes)} classes into {path}')

def islr (model, db, hashes, mark_inputs, batch_size=32, top_k=[1, 5], max_units=None, artifacts_dir=None):
    """
    Classifies every mark of db that is bound to one of the model's classes. hashes are the model's classes in label order.

    Returns (metrics, per_unit):

       metrics: {'num_marks', 'top1', 'top5', 'synonym_top1', 'synonym_top5', ...}
       per_unit: {caption unit: [{'sign_id', 'frame', 'top', 'top_synonyms'}]}, one entry per mark
    """
    synonym_classes = release_dataset.synonym_classes(db)

    device = next(model.parameters()).device

    class_index = {h: i for i, h in enumerate(hashes)}
    class_to_group, groups = synonym_groups(synonym_classes, class_index)  # (C,), G

    out, scores, labels, rows = defaultdict(list), [], [], []
    for key, marks, batch, skipped_marks in unit_mark_batches(db, class_index, mark_inputs, batch_size, max_units) :
        assert not skipped_marks, f'(islr): {len(skipped_marks)} marks of {key} raised EmptyKeypointSide, e.g. {skipped_marks[0]}'
        batch_scores = model.class_scores_batched(batch.to(device))  # (B, num_classes)

        top = batch_scores.topk(max(top_k), dim=1)
        top_synonyms = top_k_with_synonyms(batch_scores, synonym_classes, class_index, max(top_k))

        for (sign_id, frame), raw, merged in zip(marks, top_entries(top, hashes), top_entries(top_synonyms, hashes)) :
            out[key].append({'sign_id': sign_id, 'frame': frame, 'top': raw, 'top_synonyms': merged})

        scores.append(batch_scores)
        labels.extend(class_index[sign_id] for sign_id, _ in marks)
        rows.extend((key, sign_id, frame) for sign_id, frame in marks)

    scores, labels = torch.cat(scores), torch.tensor(labels)  # (N, num_classes), (N,)
    if artifacts_dir is not None :
        write_islspot_scores(artifacts_dir, scores, labels, hashes, rows)
    metrics = {'num_marks': scores.shape[0], **raw_and_synonym_top_k_metrics(scores, labels, class_to_group, groups, top_k)}
    return metrics, dict(out)

def raw_and_synonym_top_k_metrics (scores, labels, class_to_group, groups, top_k) :
    """ top{k} and per_class_top{k} of scores (N, C) against labels (N,), and the same with synonym_ in front over the synonym classes,
    where a synonym class scores the sum of its members and a label becomes its synonym class """
    group_scores = synonym_group_scores(scores.cpu(), class_to_group, groups)  # (N, G)
    group_labels = class_to_group[labels]  # (N,)
    metrics = {}
    for k in top_k :
        metrics[f'top{k}'] = top_k_accuracy(scores, labels, k)
        metrics[f'per_class_top{k}'], metrics['per_class_classes'] = per_class_top_k_accuracy(scores, labels, k)
        metrics[f'synonym_top{k}'] = top_k_accuracy(group_scores, group_labels, k)
        metrics[f'synonym_per_class_top{k}'], metrics['synonym_per_class_classes'] = per_class_top_k_accuracy(group_scores, group_labels, k)
    return metrics

if __name__ == "__main__" :
    parser = argparse.ArgumentParser(description='Top-5 predictions of a recognition run on the window around each bound mark of ISL-Spot')
    parser.add_argument('--run_dir', type=str, required=True,
                        help='A recognition run with config.yaml and checkpoints/last.safetensors, e.g. $ISL_ROOT/runs/t03_corpus_swin_full_finetune_raw.')
    parser.add_argument('--batch_size', type=int, default=32, help='Marks per model call. Default: 32.')
    parser.add_argument('--max_units', type=int, default=None, help='Score only the first N units. Default: all.')
    parser.add_argument('--out_json', type=str, required=True,
                        help='JSON to write: {"<video>_<start>_<end>": {marks, caption, tokens}}, marks as islr returns them. The metrics go '
                             'beside it as <output stem>_metrics.json, with the run.')
    args = parser.parse_args()
    assert args.out_json.endswith('.json'), f'(main): --out_json must end with .json, got {args.out_json}'

    torch.set_float32_matmul_precision('medium')
    run_dir = args.run_dir
    db = release_dataset.ANNOTATIONS_DB
    model, _ = load_run_module(run_dir, load_run_config(run_dir))
    model = model.eval().cuda()
    hashes, _ = run_class_vocab(run_dir)
    metrics, out = islr(model, db, hashes, VideoMarkInputs(), batch_size=args.batch_size, max_units=args.max_units)
    print('(main):', {key: round(value, 3) for key, value in metrics.items()})

    caption_units = release_dataset.isl_spot_units(db)
    fps = {h: video_frame_rate(h) for h in {s['video_hash'] for s in caption_units}}
    units = {caption_unit_key(s['video_hash'], s, fps[s['video_hash']]): s for s in caption_units}
    os.makedirs(osp.dirname(osp.abspath(args.out_json)), exist_ok=True)
    metrics_path = args.out_json[:-len('.json')] + '_metrics.json'
    write_json_atomic(metrics_path, {'run_dir': run_dir, 'max_units': args.max_units, 'metrics': metrics})
    print(f'(main): wrote {metrics_path}')
    # The --out_json file is written last. scripts/reproduce.sh skips a command whose --out_json file is there,
    # so that file must not exist before the metrics file does.
    write_json_atomic(args.out_json, {
        f'{key[0]}_{key[1]}_{key[2]}': {
            'marks': marks,
            'caption': units[key]['cap_text'],
            'tokens': units[key]['tokens']
        }
        for key, marks in out.items()
    })
    print(f'(main): wrote {len(out)} units to {args.out_json}')
