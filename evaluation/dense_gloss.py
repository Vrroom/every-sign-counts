"""Spotting on ISL-Spot: for every sign marked in a caption unit, find the 16-frame window of that unit where it is signed, Recall@1 and Recall@5.

Run from the repo root as:
    python -m evaluation.dense_gloss --baseline swin_cosine --out_json results/spotting_swin_pretrained.json
    python -m evaluation.dense_gloss --baseline signmatch_cosine --out_json results/spotting_signmatch_pretrained.json
    python -m evaluation.dense_gloss --expt_dir $ISL_ROOT/runs/t01_swin_p100_phase6 --out_json results/spotting_swin_finetuned.json
    python -m evaluation.dense_gloss --expt_dir $ISL_ROOT/runs/t01_signmatch_p100_phase6 --out_json results/spotting_signmatch_finetuned.json
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

import isl_utils as iu
from data.video_loading import frames_to_tensor
from evaluation.retrieval import annotated_start_positions, topk_indices
from helpers import load_model
from sign_detect.signer_localization import measure_crop
from sign_detect.video_preprocess import crop_frame
from data import release_dataset
from config_utils import load_run_config
from models.cosine_baseline import PretrainedBaseline

WINDOW_LEN = 16
STRIDE = 1
FRAME_SIZE = 256

TOKEN_HALF_SPAN = WINDOW_LEN // 2

FILMED_SIGN_KIND = 'clip'


def video_frame_rate (video_hash) :
    """ Returns the frames per second of the ISL-Spot video with this hash """
    path = release_dataset.isl_spot_video(video_hash)
    cap = cv2.VideoCapture(path)
    assert cap.isOpened(), f'(video_frame_rate): cannot open {path}'
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    assert fps > 0, f'(video_frame_rate): {path} reports fps={fps}'
    return fps

def segment_key (video_hash, submission, fps) :
    """
    Returns the caption unit as (video hash, first frame, end frame). The end frame is excluded.

    Example: a unit from 2.44 s to 19.8 s of a 25 fps video -> ('065e0e8f', 61, 495)
    """
    start = int(round(submission['cap_start'] * fps))
    end = int(round(submission['cap_end'] * fps))
    return (video_hash, start, end)


def window_starts (segment_start, segment_end, window_len=WINDOW_LEN, stride=STRIDE) :
    """
    Returns the first frame of every window in [segment_start, segment_end), as frame numbers of the video.

    Example: window_starts(61, 81) -> [61, 62, 63, 64, 65]
    """
    last = segment_end - window_len
    if last < segment_start:
        return []
    return list(range(segment_start, last + 1, stride))


def features_for_windows (model, frames, starts, base_frame, device, batch_size=32) :
    """ Returns the [len(starts), D] backbone features of the 16-frame windows that start at the frames in starts """
    feats = []
    with torch.no_grad():
        for i in range(0, len(starts), batch_size):
            batch = torch.stack([
                frames_to_tensor(frames, range(s - base_frame, s - base_frame + WINDOW_LEN))
                for s in starts[i: i + batch_size]
            ], dim=0).to(device).to(model.dtype)
            feats.append(model.model.get_features(batch).float().cpu())
    return torch.cat(feats, dim=0)


def cropped_unit_frames (video_hash, keys, frame_size=FRAME_SIZE) :
    """
    Yields (caption unit, frames) for each caption unit in keys. The keys are all of one video and sorted by first frame.

    frames is a list of [frame_size, frame_size, 3] uint8 RGB frames, cropped to the signer of that unit.
    """
    assert all(k[0] == video_hash for k in keys), f'(cropped_unit_frames): keys of other videos than {video_hash}'
    assert list(keys) == sorted(keys, key=lambda k: k[1]), f'(cropped_unit_frames): keys of {video_hash} are not sorted by start'
    path = release_dataset.isl_spot_video(video_hash)
    cap = cv2.VideoCapture(path)
    assert cap.isOpened(), f'(cropped_unit_frames): cannot open {path}'
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    geometries = {k: measure_crop(iu.hash_to_pose_path(video_hash), k[1], k[2] - 1, width, height)
                  for k in tqdm(keys, desc=f'  crop boxes {video_hash[:8]}', leave=False)}

    open_segments = {}
    cursor, index = 0, 0
    last_needed = max(k[2] for k in keys)
    while cursor < last_needed:
        ok, frame = cap.read()
        if not ok:
            break
        while index < len(keys) and keys[index][1] <= cursor:
            open_segments[keys[index]] = []
            index += 1
        if open_segments:
            # The crop box differs per unit, so the crop happens per unit rather
            # than once on the shared frame.
            for key, buffer in open_segments.items():
                if key[1] <= cursor < key[2]:
                    cropped = crop_frame(frame, geometries[key])
                    buffer.append(cv2.resize(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB),
                                             (frame_size, frame_size)))
            for key in [k for k in open_segments if cursor + 1 >= k[2]]:
                yield key, open_segments.pop(key)
        cursor += 1
    cap.release()

    for key, frames in open_segments.items():
        yield key, frames


def load_caption_units (video_hash, caption_units, mark_inputs) :
    """
    Yields (caption unit, number of rows, rows) for each caption unit, one at a time. rows holds one model-ready frame per frame of the unit.

    Example, with mark_inputs = VideoMarkInputs():

       caption_units = (('065e0e8f', 61, 495), ('065e0e8f', 495, 900))

       ('065e0e8f', 61, 495),  434, [434, 3, 256, 256] uint8 tensor
       ('065e0e8f', 495, 900), 405, [405, 3, 256, 256] uint8 tensor

    A unit whose end runs past the end of the video has fewer rows than its key says.
    """
    if mark_inputs.frame_size is None :
        units = [(caption_unit, None) for caption_unit in caption_units]
    else :
        units = cropped_unit_frames(video_hash, caption_units, mark_inputs.frame_size)
    for caption_unit, unit_frames in tqdm(units, total=len(caption_units), desc=f'  units {video_hash[:8]}', leave=False) :
        unit_rows = mark_inputs.unit_rows(caption_unit, unit_frames)
        yield caption_unit, mark_inputs.row_count(unit_rows), unit_rows


def collect_target_video_features (model, db) :
    """ Returns {caption unit: [N_windows, D] features}, the backbone features of every 16-frame window of every caption unit of db """
    device = next(model.parameters()).device
    by_video = defaultdict(list)
    for submission in release_dataset.isl_spot_units(db):
        by_video[submission['video_hash']].append(submission)

    out = {}
    for video_hash, submissions in tqdm(sorted(by_video.items()), desc='target features'):
        fps = video_frame_rate(video_hash)
        keys = sorted({segment_key(video_hash, s, fps) for s in submissions},
                      key=lambda k: k[1])
        for key, frames in cropped_unit_frames(video_hash, keys):
            starts = window_starts(key[1], key[1] + len(frames))
            out[key] = features_for_windows(model, frames, starts, key[1], device) \
                if starts else torch.zeros(0, 768)
        short = [k for k in keys if out[k].shape[0] == 0]
        assert not short, \
            f'(collect_target_video_features): {len(short)} units decoded to fewer than ' \
            f'{WINDOW_LEN} frames, e.g. {short[:2]}'
    return out


def corpus_store () :
    """ Returns the CorpusStore of the classifiers' classes: each sign's dictionary clip and its ISL-5K clips """
    hashes, _ = release_dataset.class_vocab()
    return release_dataset.corpus_store(release_dataset.ANNOTATIONS_DB, release_dataset.ALL_ROUNDS, hashes)


def annotated_sign_ids (db) :
    """ Returns the sorted hashes of the dictionary signs that at least one mark of db is bound to """
    tokens = [t for s in release_dataset.isl_spot_units(db) for t in s['tokens']]
    filmed = {t['sign_id'] for t in tokens
              if t['sign_id'] and t['sign_kind'] == FILMED_SIGN_KIND}
    mocap = {t['sign_id'] for t in tokens if t['sign_id'] and t['sign_kind'] != FILMED_SIGN_KIND}
    unbound = sum(1 for t in tokens if not t['sign_id'])
    print(f'(annotated_sign_ids): {len(tokens)} tokens -> {len(filmed)} filmed signs; '
          f'skipped {len(mocap)} mocap-only signs and {unbound} unbound tokens')
    return sorted(filmed)


def reference_paths_for_sign (store, sign_id, use_corpus_positives=True) :
    """
    Returns the reference clips of one sign: [dictionary clip, then its ISL-5K clips sorted by path].

    With use_corpus_positives off, only the dictionary clip is returned.
    """
    entry = store.entries.get(sign_id)
    if entry is None or not entry.source:
        return []
    return [entry.source] + (sorted(entry.positives) if use_corpus_positives else [])


def reference_features (model, store, sign_id, mark_inputs, sublocalization=None, use_corpus_positives=True, batch_size=32) :
    """ Returns the [R, D] backbone features of one sign's R reference clips. Row 0 is the dictionary clip """
    paths = reference_paths_for_sign(store, sign_id, use_corpus_positives)
    assert paths, f'(reference_features): the store has no dictionary clip for {sign_id}'
    device = next(model.parameters()).device

    clips = []
    for p in paths :
        clips.append(mark_inputs.reference_model_input(p, sign_id, store, sublocalization))
    feats = []
    with torch.no_grad():
        for i in range(0, len(clips), batch_size):
            batch = torch.stack(clips[i: i + batch_size], dim=0).to(device).to(model.dtype)
            feats.append(model.model.get_features(batch).float().cpu())
    return torch.cat(feats, dim=0)


def collect_source_video_features (model, db, store=None, sublocalization=None,
                                   use_corpus_positives=True, batch_size=32) :
    """ Returns {sign hash: [R, D] features} for every class that a mark of db is bound to. Row 0 is the dictionary clip """
    from evaluation.islr_islspot import VideoMarkInputs 
    if store is None:
        store = corpus_store()

    out, missing = {}, []
    for sign_id in tqdm(annotated_sign_ids(db), desc='source features'):
        if not reference_paths_for_sign(store, sign_id, use_corpus_positives):
            missing.append(sign_id)
            continue
        out[sign_id] = reference_features(model, store, sign_id, VideoMarkInputs(), sublocalization, use_corpus_positives, batch_size)
    if missing:
        print(f'(collect_source_video_features): {len(missing)} signs have no corpus entry '
              f'and are skipped, e.g. {missing[:3]}')
    return out


def map_target_clips_segments_to_source_hash (db) :
    """
    Returns {caption unit: {sign hash: [frames where that sign is marked in the unit]}}, for the marks bound to a dictionary sign.

    Example:

       {('065e0e8f', 61, 495): {'4fa916b4': [65, 141],
                                'f412d0a2': [122, 129],
                                'fc78b2dd': [116],
                                ...}}

    A mark whose frame falls outside its own caption unit is dropped.
    """
    out = defaultdict(lambda: defaultdict(list))
    dropped = 0
    for submission in release_dataset.isl_spot_units(db):
        fps = video_frame_rate(submission['video_hash'])
        key = segment_key(submission['video_hash'], submission, fps)
        for token in submission['tokens']:
            if not token['sign_id'] or token['sign_kind'] != FILMED_SIGN_KIND:
                continue
            frame = int(round(token['t'] * fps))
            if not key[1] <= frame < key[2]:
                dropped += 1
                continue
            out[key][token['sign_id']].append(frame)
    print(f'(map_target_clips_segments_to_source_hash): dropped {dropped} marked frames '
          f'that fall outside their own caption unit')
    return {key: {sign: sorted(frames) for sign, frames in signs.items()}
            for key, signs in out.items()}

def per_reference_distances (model, src_feats, tgt_feats, chunk=256) :
    """
    Returns [M, N] distances between M reference clips and N windows, from their features [M, D] and [N, D]. Low means similar.

    A distance is 1 - the model's similarity score for the pair.
    """
    assert src_feats.dim() == 2 and tgt_feats.dim() == 2, \
        f'(per_reference_distances): expected [M, 768] and [N, 768], got ' \
        f'{tuple(src_feats.shape)} and {tuple(tgt_feats.shape)}'
    assert src_feats.shape[1] == tgt_feats.shape[1], \
        f'(per_reference_distances): feature widths differ, ' \
        f'{src_feats.shape[1]} vs {tgt_feats.shape[1]}'

    device = next(model.parameters()).device
    src = src_feats.to(device).to(model.dtype)
    tgt = tgt_feats.to(device).to(model.dtype)
    m, n = src.shape[0], tgt.shape[0]

    out = torch.empty(m, n, dtype=torch.float32)
    for i in range(0, n, chunk):
        block = tgt[i: i + chunk]
        k = block.shape[0]
        x1 = src.unsqueeze(1).expand(m, k, -1).reshape(m * k, -1)
        x2 = block.unsqueeze(0).expand(m, k, -1).reshape(m * k, -1)
        predictions = model.model.compute_prediction_from_features(x1, x2).view(m, k)
        out[:, i: i + k] = (1.0 - predictions.float()).cpu()
    return out

def annotated_window_starts (starts, frames) :
    """
    Returns the window starts among `starts` that are correct for a sign marked at any of `frames`.

    A mark is a single frame, so the sign is taken to span the 16 frames centred on it.
    A window is correct if it shares at least one frame with that span.

    Example: a mark at frame 100 spans frames 92 to 107, so the windows that start at frames 77 to 107 are correct.
    """
    segments = [{'start_frame': f - TOKEN_HALF_SPAN, 'end_frame': f + TOKEN_HALF_SPAN - 1}
                for f in frames]
    return set(annotated_start_positions(starts, WINDOW_LEN, segments))


def evaluate_dense_gloss (model, db, store=None, sublocalization=None, top_k_list=(1, 5),
                          use_corpus_positives=True, dump_dir=None, dump_key='head',
                          target_feature_map=None, src_feature_map=None) :
    """
    Sign spotting on ISL-Spot. Returns {'summary': {...}, 'per_query': [...]}, and summary['recall']['1'] is Recall@1.

    A query is one sign marked in one caption unit. For each query:

       1. every 16-frame window of the unit gets a distance to the sign's reference clips
       2. the k closest windows are the predictions, taken closest first and at least 16 frames apart
       3. the query is a hit if one prediction is a correct window (see annotated_window_starts)

    Recall@k is the share of queries that are hits. A query whose sign is not one of the classes is skipped.

    Example: OLD is marked at frame 116 of caption unit ('065e0e8f', 61, 495).
    With k = 1, the query is a hit if the closest window starts between frames 93 and 123.
    """
    # embed all the target features
    if target_feature_map is None:
        target_feature_map = collect_target_video_features(model, db)
    # embed all the relevant source features.
    if src_feature_map is None:
        src_feature_map = collect_source_video_features(
            model, db, store=store, sublocalization=sublocalization,
            use_corpus_positives=use_corpus_positives)
    annotations = map_target_clips_segments_to_source_hash(db)

    rows, skipped, dumps = [], 0, {}
    for key, signs in tqdm(sorted(annotations.items()), desc='dense gloss queries'):
        tgt_feats = target_feature_map[key]
        starts = window_starts(key[1], key[2])
        for src_hash, frames in sorted(signs.items()):
            if src_hash not in src_feature_map:
                skipped += 1
                continue
            matrix = per_reference_distances(model, src_feature_map[src_hash], tgt_feats)
            distances = matrix.mean(dim=0).numpy()
            picks = topk_indices(distances, max(top_k_list), WINDOW_LEN)
            if dump_dir is not None:
                dumps[f'{key[0]}_{key[1]}_{key[2]}_{src_hash}'] = matrix.numpy()
            valid = annotated_window_starts(starts, frames)
            rank = next((i + 1 for i, p in enumerate(picks) if starts[p] in valid), None)
            rows.append({
                'video_hash': key[0],
                'segment': [key[1], key[2]],
                'sign_id': src_hash,
                'n_references': int(src_feature_map[src_hash].shape[0]),
                'n_windows': len(starts),
                'n_marked': len(frames),
                'n_valid_windows': len(valid),
                'rank': rank,
            })
    if skipped:
        print(f'(evaluate_dense_gloss): skipped {skipped} queries whose sign has no '
              f'corpus entry to embed')
    if dump_dir is not None:
        refs_dir = Path(dump_dir) / 'refs'
        refs_dir.mkdir(parents=True, exist_ok=True)
        np.savez(refs_dir / f'{dump_key}.npz', **dumps)

    total = len(rows)
    assert total, '(evaluate_dense_gloss): no scorable queries'
    summary = {
        'queries': total,
        'caption_units': len({(r['video_hash'], tuple(r['segment'])) for r in rows}),
        'signs': len({r['sign_id'] for r in rows}),
        'skipped_queries': skipped,
        'recall': {str(k): sum(r['rank'] is not None and r['rank'] <= k for r in rows) / total
                   for k in top_k_list},
        'hits': {str(k): sum(r['rank'] is not None and r['rank'] <= k for r in rows)
                 for k in top_k_list},
    }
    return {'summary': summary, 'per_query': rows}

if __name__ == "__main__" :
    parser = argparse.ArgumentParser(description='Spotting on ISL-Spot: Recall@k of a finetuned pair model or of a pretrained backbone')
    parser.add_argument('--expt_dir', type=str, default=None,
                        help='Run folder of a pair model finetuned on all six rounds, with config.yaml and checkpoints/last.safetensors, '
                             'e.g. $ISL_ROOT/runs/t01_swin_p100_phase6. Its trained head scores each window against the dictionary clip '
                             'and the ISL-5K clips of the sign. Give this or --baseline.')
    parser.add_argument('--baseline', type=str, default=None, choices=['swin_cosine', 'signmatch_cosine'],
                        help='Score without a run, by cosine against the dictionary clip alone: swin_cosine on the BOBSL-pretrained '
                             'Video Swin, signmatch_cosine on the released SignMatch clip encoder.')
    parser.add_argument('--out_json', type=str, required=True,
                        help='Where to write the summary and the per-query results JSON.')
    args = parser.parse_args()
    assert (args.expt_dir is None) != (args.baseline is None), '(main): give exactly one of --expt_dir and --baseline'

    torch.set_float32_matmul_precision('medium')
    if args.baseline == 'swin_cosine' :
        model = PretrainedBaseline()
    elif args.baseline == 'signmatch_cosine' :
        model = PretrainedBaseline(kind='signmatch')
    else :
        config = load_run_config(args.expt_dir)
        trained_on = [phase.name for phase in config.data.params.phases]
        all_rounds = [f'phase{r}' for r in release_dataset.ALL_ROUNDS]
        assert trained_on == all_rounds, f'(main): {args.expt_dir} was trained on {trained_on}; the references here are the clips of {all_rounds}'
        model = load_model(args.expt_dir, enable_bfloat16=False)
    model = model.to('cuda').eval()

    use_corpus_positives = args.baseline is None
    sublocalization = release_dataset.sublocalization(release_dataset.SUBLOCALIZATION_JSON) if use_corpus_positives else None
    results = evaluate_dense_gloss(model, release_dataset.ANNOTATIONS_DB, store=corpus_store(), sublocalization=sublocalization,
                                   use_corpus_positives=use_corpus_positives)
    results['summary']['expt_dir'] = args.baseline or args.expt_dir
    results['summary']['use_corpus_positives'] = use_corpus_positives

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as fp :
        json.dump(results, fp, indent=2)

    summary = results['summary']
    print(f'\n{summary["queries"]} queries over {summary["caption_units"]} caption units '
          f'and {summary["signs"]} signs')
    for k in sorted(summary['recall'], key=int) :
        print(f'  R@{k:<3} {summary["recall"][k]:.3f}  {summary["hits"][k]}/{summary["queries"]}')
    print(f'wrote {out_path}')
