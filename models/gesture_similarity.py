import pytorch_lightning as pl
import torch
from torch import nn
import torch.nn.functional as F
from models.backbones import BACKBONES
from einops._torch_specific import allow_ops_in_compiled_graph  # requires einops>=0.6.1
allow_ops_in_compiled_graph()

class MLP(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        num_layers,
        sigmoid_output=False,
    ) :
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )
        self.sigmoid_output = sigmoid_output

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        if self.sigmoid_output:
            x = F.sigmoid(x)
        return x

class GestureSimilarityModel (nn.Module) :

    def __init__ (self, params) :
        super().__init__()
        use_checkpoint = bool(params.use_gradient_checkpointing)
        self.backbone_name = params.backbone
        assert self.backbone_name in BACKBONES, \
            f'(GestureSimilarityModel::__init__): unknown backbone {self.backbone_name!r}, expected one of {sorted(BACKBONES)}'
        spec = BACKBONES[self.backbone_name]
        self.swin = spec.load(use_checkpoint=use_checkpoint)
        self.transforms = spec.transforms
        feature_dim = spec.feature_dim
        self.finetune = bool(params.finetune_swin_backbone)
        self.finetune_full = bool(params.finetune_full_backbone)
        self.finetune_params = []
        self.label_smoothing = float(params.label_smoothing)
        self.inbatch_ce_weight = float(params.inbatch_ce_weight)
        self.inbatch_ce_tau = float(params.inbatch_ce_tau)

        if self.finetune_full:
            # Finetune entire backbone
            self.swin.train()
            for p in self.swin.parameters():
                p.requires_grad = True
            self.finetune_params = list(self.swin.parameters())
        elif self.finetune:
            # Finetune only layer 3 (existing behavior)
            assert spec.layer3_module is not None, \
                f'(GestureSimilarityModel::__init__): finetune_swin_backbone trains Swin layer 3 only; ' \
                f'got backbone {self.backbone_name!r}, use finetune_full_backbone instead'
            for name, param in self.swin.named_parameters():
                param.requires_grad = False
            layer_to_train = self.swin.get_submodule(spec.layer3_module)
            layer_to_train.train()
            for p in layer_to_train.parameters():
                p.requires_grad = True
            self.finetune_params = list(layer_to_train.parameters())
        else:
            # Freeze all
            self.swin.eval()
            for param in self.swin.parameters():
                param.requires_grad = False

        self.encoder = MLP(feature_dim * 4, 1024, 1, 2, sigmoid_output=False)
        self.binary_cross_entropy_loss = nn.BCEWithLogitsLoss()

    @torch.no_grad()
    def get_features (self, x) :
        self._validate_input(x)
        x_pr = self.transforms(x)
        return self.swin(x_pr)

    @torch.no_grad()
    def compute_prediction_from_features (self, x1_feat, x2_feat): 
        interactions = torch.cat(
            [x1_feat, x2_feat, torch.abs(x1_feat - x2_feat), x1_feat * x2_feat],
            dim=1
        )
        logits = self.encoder(interactions).squeeze(-1)
        predictions = torch.sigmoid(logits)
        return predictions 

    @torch.no_grad()
    def predict_from_features_and_video (self, x1_feat, x2_video):
        """x1_feat: [B, D] pre-computed features, D = 768 for swin and 512 for signmatch; x2_video: [B, 3, 16, 256, 256] raw video."""
        self._validate_input(x2_video)
        x2_feat = self.swin(self.transforms(x2_video))
        return self.compute_prediction_from_features(x1_feat, x2_feat)

    @torch.no_grad()
    def compute_dist_from_features (self, x1_feat, x2_feat):
        return 1. - self.compute_prediction_from_features(x1_feat, x2_feat)

    def forward_predictions (self, x1, x2) : 
        self._validate_input(x1)
        self._validate_input(x2)

        x1_processed = self.transforms(x1)
        x2_processed = self.transforms(x2)

        if self.finetune or self.finetune_full:
            x1_feat = self.swin(x1_processed)  # [B, D]
            x2_feat = self.swin(x2_processed)  # [B, D]
        else:
            with torch.no_grad():
                x1_feat = self.swin(x1_processed)  # [B, D]
                x2_feat = self.swin(x2_processed)  # [B, D]

        interactions = torch.cat(
            [x1_feat, x2_feat, torch.abs(x1_feat - x2_feat), x1_feat * x2_feat],
            dim=1
        )

        logits = self.encoder(interactions).squeeze(-1)
        predictions = torch.sigmoid(logits)
        return logits, predictions

    def forward_predictions_only (self, x1, x2) :
        self._validate_input(x1)
        self._validate_input(x2)

        x1_processed = self.transforms(x1)
        x2_processed = self.transforms(x2)

        if self.finetune or self.finetune_full:
            x1_feat = self.swin(x1_processed)  # [B, D]
            x2_feat = self.swin(x2_processed)  # [B, D]
        else:
            with torch.no_grad():
                x1_feat = self.swin(x1_processed)  # [B, D]
                x2_feat = self.swin(x2_processed)  # [B, D]

        interactions = torch.cat(
            [x1_feat, x2_feat, torch.abs(x1_feat - x2_feat), x1_feat * x2_feat],
            dim=1
        )

        logits = self.encoder(interactions).squeeze(-1)
        predictions = torch.sigmoid(logits)
        return predictions

    def forward_baseline (self, x1, x2) :
        self._validate_input(x1)
        self._validate_input(x2)

        x1_processed = self.transforms(x1)
        x2_processed = self.transforms(x2)

        if self.finetune or self.finetune_full:
            x1_feat = self.swin(x1_processed)  # [B, D]
            x2_feat = self.swin(x2_processed)  # [B, D]
        else:
            with torch.no_grad():
                x1_feat = self.swin(x1_processed)  # [B, D]
                x2_feat = self.swin(x2_processed)  # [B, D]

        x1_feat = F.normalize(x1_feat, dim=1)
        x2_feat = F.normalize(x2_feat, dim=1)

        dot_product = torch.sum(x1_feat * x2_feat, dim=1) # [B] 

        return dot_product

    def _validate_input (self, x):
        assert isinstance(x, torch.Tensor), f'(GestureSimilarityModel::_validate_input): expected torch.Tensor, got {type(x)}'
        assert x.dim() == 5, f'(GestureSimilarityModel::_validate_input): expected shape [B, 3, 16, 256, 256], got {tuple(x.shape)}'
        assert x.shape[1] == 3, f'(GestureSimilarityModel::_validate_input): expected 3 channels, got {x.shape[1]}'
        assert x.shape[2] == 16, f'(GestureSimilarityModel::_validate_input): expected 16 frames, got {x.shape[2]}'
        assert x.shape[3] == 256 and x.shape[4] == 256, f'(GestureSimilarityModel::_validate_input): expected 256x256 frames, got {tuple(x.shape[3:])}'
        assert x.min() >= 0 and x.max() <= 255, f'(GestureSimilarityModel::_validate_input): expected values in 0..255, got min={x.min()}, max={x.max()}'

class GestureSimilarityModule(pl.LightningModule):

    def __init__(self, params):
        super().__init__()
        self.params = params
        self.model = GestureSimilarityModel(params)

    @classmethod
    def from_backbone (cls, backbone, use_gradient_checkpointing, finetune_full_backbone) :
        """ Returns a GestureSimilarityModule over the pretrained backbone named `backbone` ('swin' | 'signmatch'). Every other param takes its default """
        from omegaconf import OmegaConf
        from config_utils import LEGACY_DEFAULTS
        params = OmegaConf.create({
            **LEGACY_DEFAULTS,
            'backbone': backbone,
            'use_gradient_checkpointing': int(use_gradient_checkpointing),
            'finetune_full_backbone': int(finetune_full_backbone),
        })
        OmegaConf.set_struct(params, True)
        return cls(params)
