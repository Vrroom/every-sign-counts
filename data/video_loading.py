import cv2
import numpy as np
import torch

TARGET_FPS = 25  # frame rate an ISL-Live video is subsampled to


def open_video (path) :
    """ Returns the cv2 capture of the clip at path """
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), f'(open_video): cannot open {path}'
    return cap


def target_fps_frame_indices (num_frames, video_fps) :
    """ Returns indices that subsample a video with `num_frames` and `video_fps` to TARGET_FPS """
    if video_fps > TARGET_FPS and num_frames > 0 :
        n_output = int(num_frames * TARGET_FPS / video_fps)
        return np.linspace(0, num_frames - 1, n_output, dtype=int)
    return np.arange(num_frames)


def frames_to_tensor (frames, indices) :
    """ Returns the [C, T, H, W] float tensor of frames[i] for i in indices """
    chunk = [torch.from_numpy(frames[i]).permute(2, 0, 1).float() for i in indices]
    return torch.stack(chunk, dim=1)


def middle_window_indices (n_frames, window_len) :
    """ Returns the middle window_len frame indices of an n_frames clip. A shorter clip gets window_len indices spread evenly over it """
    assert n_frames > 0, f'(middle_window_indices): clip has no frames, n_frames={n_frames}'
    if n_frames < window_len :
        return np.linspace(0, n_frames - 1, window_len).astype(int)
    start = (n_frames - window_len) // 2
    return np.arange(start, start + window_len)


def pad_to_square(frame):
    """ Returns the frame padded to a square with gray borders on its shorter side """
    h, w = frame.shape[:2]
    if h == w:
        return frame

    size = max(h, w)
    padded = np.full((size, size, 3), 128, dtype=frame.dtype)

    y_offset = (size - h) // 2
    x_offset = (size - w) // 2
    padded[y_offset:y_offset+h, x_offset:x_offset+w] = frame

    return padded


def preprocess_frame(frame):
    """ Returns the frame in RGB, padded to a square and resized to 256x256. Inputs and outputs are uint8 """
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = pad_to_square(frame)
    return cv2.resize(frame, (256, 256), interpolation=cv2.INTER_LINEAR)


def video_to_frames(path):
    """ Returns the preprocessed frames of the video at path, subsampled to TARGET_FPS """
    cap = open_video(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"(video_to_frames): Input video FPS: {fps}")

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(preprocess_frame(frame))
    cap.release()

    return [frames[i] for i in target_fps_frame_indices(len(frames), fps)]


def frames_to_padded_tensor(frames, window_len=16):
    """ Returns one uint8 [n_frames, 3, 256, 256] tensor of the frames, padded with copies of the last frame up to window_len """
    if len(frames) < window_len:
        frames = frames + [frames[-1]] * (window_len - len(frames))
    return torch.from_numpy(np.stack(frames, axis=0).transpose((0, 3, 1, 2)))


def video_to_frame_tensor(path, window_len=16):
    """ Returns the uint8 [n_frames, 3, 256, 256] frame tensor of the video at path """
    frames = video_to_frames(path)
    assert len(frames) > 0, "(video_to_frame_tensor): Video has no frames"
    return frames_to_padded_tensor(frames, window_len)
