from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
import warnings

from data.video_loading import middle_window_indices, open_video


def load_video_frames(
    video_path: Path, resize_hw: Tuple[int, int]
) -> Tuple[List[np.ndarray], float]:
    cap = open_video(video_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, resize_hw, interpolation=cv2.INTER_LINEAR)
        frames.append(frame.astype(np.float32))
    cap.release()
    return frames, fps


def reference_window_frame_indices(path, decoded_frame_count, window_len, sublocalization=None):
    """
    Returns the window_len frame indices of a reference clip that are shown to the model.

    A dictionary clip holds one sign from start to end, so its frames are spread evenly over the whole clip.
    An ISL-5K clip (file name starts with detected_) has extra frames around the sign, so its sublocalization record says which frames to take.
    """
    assert decoded_frame_count > 0, f'(reference_window_frame_indices): no frames decoded from {path}'
    if not Path(path).name.startswith('detected_'):
        if decoded_frame_count < window_len:
            warnings.warn(
                f"Clip too short ({decoded_frame_count} frames) for window_len={window_len}; "
                "repeating last frame to pad."
            )
            return np.concatenate([np.arange(decoded_frame_count), np.full(window_len - decoded_frame_count, decoded_frame_count - 1)])
        return np.linspace(0, decoded_frame_count - 1, window_len, dtype=int)
    if sublocalization is None:
        return middle_window_indices(decoded_frame_count, window_len)

    assert str(path) in sublocalization, \
        f'(reference_window_frame_indices): no sublocalization record for {path}'
    rec = sublocalization[str(path)]
    assert rec['n_frames'] == decoded_frame_count, \
        f'(reference_window_frame_indices): record n_frames {rec["n_frames"]} != {decoded_frame_count} decoded frames for {path}'
    start, end = rec['start_frame'], rec['end_frame']
    if rec['policy'] == 'linspace':
        return np.linspace(start, end - 1, window_len).astype(int)
    assert rec['policy'] == 'explicit', \
        f'(reference_window_frame_indices): unknown policy {rec["policy"]!r} for {path}'
    assert end - start == window_len, \
        f'(reference_window_frame_indices): explicit range [{start}, {end}) is not {window_len} frames for {path}'
    return np.arange(start, end)


def reference_to_tensor(path, window_len, sublocalization=None):
    """ Load a reference clip the way training loads it. """
    frames, _ = load_video_frames(Path(path), resize_hw=(256, 256))
    indices = reference_window_frame_indices(path, len(frames), window_len, sublocalization)
    window = [frames[i] for i in indices]
    arr = np.stack(window, axis=0).transpose((3, 0, 1, 2))
    return torch.from_numpy(np.expand_dims(arr, axis=0))


def topk_indices(dists, k, window_len):
    """ Return up to `k` indices with smallest values in `dists`, each at least `window_len` apart. """
    sorted_idx = np.argsort(dists)
    chosen = []
    for idx in sorted_idx:
        if all(abs(idx - c) >= window_len for c in chosen):
            chosen.append(idx)
            if len(chosen) == k:
                break
    return chosen

def annotated_start_positions(
    starts: Sequence[int], window_len: int, segments: List[Dict]
) -> List[int]:
    if not segments:
        return []
    start_set = set(starts)
    valid = set()
    for seg in segments:
        a_start = int(seg["start_frame"])
        a_end = int(seg["end_frame"])
        lo = a_start - (window_len - 1)
        hi = a_end
        for s in range(lo, hi + 1):
            if s in start_set:
                valid.add(s)
    return sorted(valid)
