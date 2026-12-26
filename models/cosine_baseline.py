"""Scoring a pair by the cosine of their backbone features, with no trained head."""
import torch
from torch import nn
import torch.nn.functional as F

from models.backbones import BACKBONES

class CosineBackbone (nn.Module) :
    """A backbone whose pair score is the cosine of the two features.  """

    def __init__ (self, swin=None, kind='swin') :
        super().__init__()
        assert kind in BACKBONES, f'(CosineBackbone::__init__): unknown backbone kind {kind!r}, expected one of {sorted(BACKBONES)}'
        self.kind = kind
        self.transforms = BACKBONES[kind].transforms
        self.owns_swin = swin is None # basically whether we create our own or get handed one
        self.swin = BACKBONES[kind].load() if self.owns_swin else swin
        if self.owns_swin:
            self.swin.eval()
            for parameter in self.swin.parameters():
                parameter.requires_grad = False
            print(f'(CosineBackbone::__init__): We own the backbone of {kind=}')
        self.finetune_params = []

    @torch.no_grad()
    def get_features (self, x) :
        self._validate_input(x)
        return self.swin(self.transforms(x))

    @torch.no_grad()
    def compute_prediction_from_features (self, x1_feat, x2_feat) :
        """ This doesn't read as a "prediction" i.e. probability score, but what we meant was something like similarity """ 
        return F.cosine_similarity(x1_feat.float(), x2_feat.float(), dim=1)

    @torch.no_grad()
    def compute_dist_from_features (self, x1_feat, x2_feat) :
        return (1. - self.compute_prediction_from_features(x1_feat, x2_feat)) / 2. 

    def _validate_input (self, x):
        assert isinstance(x, torch.Tensor), f'(CosineBackbone::_validate_input): expected torch.Tensor, got {type(x)}'
        assert x.dim() == 5, f'(CosineBackbone::_validate_input): expected shape [B, 3, 16, 256, 256], got {tuple(x.shape)}'
        assert x.shape[1] == 3, f'(CosineBackbone::_validate_input): expected 3 channels, got {x.shape[1]}'
        assert x.shape[2] == 16, f'(CosineBackbone::_validate_input): expected 16 frames, got {x.shape[2]}'
        assert x.shape[3] == 256 and x.shape[4] == 256, f'(CosineBackbone::_validate_input): expected 256x256 frames, got {tuple(x.shape[3:])}'
        assert x.min() >= 0 and x.max() <= 255, f'(CosineBackbone::_validate_input): expected values in 0..255, got min={x.min()}, max={x.max()}'


class PretrainedBaseline (nn.Module) :

    def __init__ (self, swin=None, kind='swin') :
        super().__init__()
        self.model = CosineBackbone(swin, kind=kind)

    @property
    def dtype (self) :
        return next(self.parameters()).dtype
