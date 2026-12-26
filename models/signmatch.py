"""SignMatch's RGB clip encoder, ported so the released weights load with strict=True."""
import os.path as osp

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_sequence

from helpers import CHECKPOINT_DIR
from models.hiera.hiera_nodec_mae import mae_hiera_base_16x224

FEATURE_DIM = 768
EMBED_DIM = 512
FRAME_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class HieraEncoder(nn.Module):
    def __init__(self, drop_path_rate, use_checkpoint=False):
        super().__init__()
        self.backbone = mae_hiera_base_16x224(
            num_classes=400, pretrained=False, drop_path_rate=drop_path_rate, use_checkpoint=use_checkpoint
        )
        self.backbone.patch_embed.proj = nn.Conv3d(
            3, 96, kernel_size=(5, 7, 7), stride=(4, 4, 4), padding=(2, 3, 3)
        )

    def forward(self, windows, cond=None):
        latent, _ = self.backbone(windows, mask_ratio=0.0, cond=cond)
        return latent


class ClassPrototypes(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.A = nn.Parameter(torch.empty(num_classes, EMBED_DIM))
        # Off the seeded stream: later modules start as they would in a model without prototypes.
        with torch.random.fork_rng(devices=[]):
            nn.init.xavier_uniform_(self.A)
        with torch.no_grad():
            self.A.copy_(F.normalize(self.A, dim=1))
        self.register_buffer("counter", torch.tensor(0, dtype=torch.long))


class ClipEncoder(nn.Module):
    def __init__(self, drop_path_rate, num_classes=None, use_checkpoint=False):
        super().__init__()
        self.backbone = HieraEncoder(drop_path_rate, use_checkpoint=use_checkpoint)
        self.fc = nn.Sequential(nn.Dropout(0.0), nn.Linear(FEATURE_DIM, EMBED_DIM))
        self.confusion = None
        if num_classes is not None:
            self.confusion = ClassPrototypes(num_classes)

    def forward(self, windows, cond=None):
        return self.backbone(windows, cond=cond)

    def classify(self, clips):
        prototypes = F.normalize(self.confusion.A, dim=1)
        embeddings = F.normalize(self.fc(self.backbone(clips)), dim=1)
        return {
            "logits": embeddings @ prototypes.T,
            "sim_confusion_matrix": prototypes @ prototypes.T,
        }

class ProjectionDict(nn.Module):
    def __init__(self, hidden_size=512, num_layers=2, dropout=0.1):
        super().__init__()
        self.lin = nn.Linear(FEATURE_DIM, hidden_size)
        self.projection_dict = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=True,
            batch_first=True,
        )
        self.proj = nn.Linear(2 * hidden_size, EMBED_DIM)

    def forward(self, features, lengths):
        sequences = torch.split(self.lin(features), lengths.tolist())
        packed = pack_sequence(sequences, enforce_sorted=False)
        _, (h_n, _) = self.projection_dict(packed)
        last_layer = torch.cat((h_n[-2], h_n[-1]), dim=1)
        return F.normalize(self.proj(last_layer), dim=-1)


class LSTMProjectionDict(nn.Module):
    def __init__(self, hidden_size=EMBED_DIM, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=FEATURE_DIM,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=0.0,
            bidirectional=False,
            batch_first=True,
        )

    def forward(self, features, lengths):
        sequences = torch.split(features, lengths.tolist())
        packed = pack_sequence(sequences, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        return F.normalize(h_n[-1], dim=-1)


DICTIONARY_HEADS = {"bilstm": ProjectionDict, "lstm": LSTMProjectionDict}

def dictionary_head_of(state):
    if any(key.startswith("projection_dict.lin.") for key in state):
        return "bilstm"
    return "lstm"

class Model(nn.Module):
    def __init__(self, chunk_size=16, num_classes=None, dictionary_head="bilstm", use_checkpoint=False):
        super().__init__()
        if dictionary_head not in DICTIONARY_HEADS:
            raise ValueError(
                f"dictionary_head {dictionary_head!r}: expected one of {sorted(DICTIONARY_HEADS)}"
            )
        self.chunk_size = chunk_size
        self.backbone = ClipEncoder(drop_path_rate=0.1, num_classes=num_classes, use_checkpoint=use_checkpoint)
        self.projection_dict = DICTIONARY_HEADS[dictionary_head]()

    def forward(self, windows=None, lengths=None, clips=None, classify=False):
        """windows: every video's windows concatenated, lengths[i] of them for video i; or clips."""
        if clips is not None and classify:
            return self.backbone.classify(clips)
        if clips is not None:
            return {"clip_embeddings": self.embed_clips(clips)}

        with torch.no_grad():
            features = torch.cat([self.backbone(chunk) for chunk in windows.split(self.chunk_size)])
        outputs = {"dictionary_z_features": self.projection_dict(features, lengths)}

        if self.training and self.backbone.confusion is not None:
            prototypes = F.normalize(self.backbone.confusion.A, dim=1)
            outputs["norm_A"] = prototypes
            outputs["sim_confusion_matrix"] = prototypes @ prototypes.T
        return outputs

    @torch.no_grad()
    def embed_clips(self, clips):
        embeddings = [
            self.backbone.fc(self.backbone(chunk)) for chunk in clips.split(self.chunk_size)
        ]
        return F.normalize(torch.cat(embeddings), dim=-1)



class SignMatchBackbone(nn.Module):

    def __init__(self, model):
        super().__init__()
        assert isinstance(model, Model), f'(SignMatchBackbone::__init__): expected a Model, got {type(model)}'
        self.encoder = model.backbone

    def forward(self, x, cond=None):
        assert isinstance(x, torch.Tensor), f'(SignMatchBackbone::forward): expected torch.Tensor, got {type(x)}'
        assert x.dim() == 5 and tuple(x.shape[1:]) == (3, 32, 224, 224), \
            f'(SignMatchBackbone::forward): expected [N, 3, 32, 224, 224], got {tuple(x.shape)}'
        return self.encoder.fc(self.encoder(x, cond=cond))

    @property
    def hiera(self):
        return self.encoder.backbone.backbone


def load_signmatch(use_checkpoint=False):
    state = torch.load(osp.join(CHECKPOINT_DIR, 'SignMatch', 'signmatch_rgb_v1.pt'), map_location='cpu', weights_only=True)
    model = Model(dictionary_head=dictionary_head_of(state), use_checkpoint=use_checkpoint)
    model.load_state_dict(state, strict=True)
    backbone = SignMatchBackbone(model)
    backbone.eval()
    return backbone.to(DEVICE)


def resize_and_normalise(x):
    """[B, 3, T, 256, 256] frames in 0..255 to SignMatch's input"""
    assert isinstance(x, torch.Tensor), f'(resize_and_normalise): expected torch.Tensor, got {type(x)}'
    assert x.dim() == 5 and x.shape[1] == 3 and tuple(x.shape[3:]) == (256, 256), \
        f'(resize_and_normalise): expected [B, 3, T, 256, 256], got {tuple(x.shape)}'
    B, C, T, H, W = x.shape
    frames = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
    frames = F.interpolate(frames, size=(FRAME_SIZE, FRAME_SIZE), mode='bilinear', align_corners=False)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=frames.dtype).reshape(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device, dtype=frames.dtype).reshape(1, 3, 1, 1)
    frames = (frames / 255. - mean) / std
    return frames.reshape(B, T, C, FRAME_SIZE, FRAME_SIZE).permute(0, 2, 1, 3, 4)


class SignMatchPreprocessing:
    """Our clip contract, [B, 3, 16, 256, 256] in 0..255, to SignMatch's [B, 3, 32, 224, 224]:
    every frame repeated twice in place (x0 x0 x1 x1 ... x15 x15), then resize_and_normalise."""

    def __call__(self, x):
        assert isinstance(x, torch.Tensor), f'(SignMatchPreprocessing::__call__): expected torch.Tensor, got {type(x)}'
        assert x.dim() == 5 and tuple(x.shape[1:]) == (3, 16, 256, 256), \
            f'(SignMatchPreprocessing::__call__): expected [B, 3, 16, 256, 256], got {tuple(x.shape)}'
        assert x.min() >= 0 and x.max() <= 255, \
            f'(SignMatchPreprocessing::__call__): expected values in 0..255, min={x.min()}, max={x.max()}'
        return resize_and_normalise(x.repeat_interleave(2, dim=2))


SM_TRANSFORMS = SignMatchPreprocessing()
