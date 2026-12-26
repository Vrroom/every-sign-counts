""" Model definitions for Isolated and Continuous sign recognition experiments. """
import pytorch_lightning as pl
import torch
from torch import nn

from helpers import load_model
from models.backbones import BACKBONES
from models.gesture_similarity import GestureSimilarityModule


def feature_dim_of (backbone) :
    return BACKBONES[backbone.model.backbone_name].feature_dim

def build_backbone (params) :
    """ Return the GestureSimilarityModule a recognition config starts from and prep it for training potentially """
    assert params.backbone in BACKBONES, f'(build_backbone): unknown backbone {params.backbone!r}, expected one of {sorted(BACKBONES)}'
    if params.init is None :
        backbone = GestureSimilarityModule.from_backbone(params.backbone, params.use_gradient_checkpointing, finetune_full_backbone=1)
    else :
        backbone = load_model(params.init, query_step=params.query_step, enable_bfloat16=False)
    assert backbone.model.backbone_name == params.backbone, \
        f'(build_backbone): params.backbone is {params.backbone!r} but {params.init} holds a {backbone.model.backbone_name!r} backbone'
    return backbone


def build_recognition_module (params) :
    assert params.protocol == 'full_finetune', \
        f'(build_recognition_module): protocol {params.protocol!r} is not part of this release, expected full_finetune'
    assert isinstance(params.num_classes, int) and params.num_classes > 1, \
        f'(build_recognition_module): num_classes must be an int above 1, got {params.num_classes!r}'
    return FullFinetuneModule(build_backbone(params), params.num_classes, params.lr)

class FullFinetuneModule (pl.LightningModule) :

    def __init__ (self, backbone, num_classes, lr) :
        super().__init__()
        self.backbone = backbone
        self.backbone.model.swin.requires_grad_(True)
        self.head = nn.Linear(feature_dim_of(backbone), num_classes)
        self.lr = lr

    def forward (self, video_tensor) :
        """ Returns [B, num_classes] logits from an input video [B, 3, 16, 256, 256] in 0..255 """
        self.backbone.model._validate_input(video_tensor)
        features = self.backbone.model.swin(self.backbone.model.transforms(video_tensor))  # (B, feature width)
        return self.head(features)

    @torch.no_grad()
    def class_scores_batched (self, video_tensor) :
        """ Returns [B, num_classes] probabilities from an input video [B, 3, 16, 256, 256] in 0..255 """
        return torch.softmax(self(video_tensor), dim=1).float().cpu()
