""" Info on loading and using backbones. """ 
from dataclasses import dataclass
from typing import Callable, Optional

from models.signmatch import load_signmatch, SM_TRANSFORMS
from models.videoswin import load_swin, VP_TRANSFORMS


@dataclass(frozen=True)
class BackboneSpec:
    load: Callable  # load(use_checkpoint) -> backbone module
    transforms: Callable  # [B, 3, 16, 256, 256] in 0..255 -> the backbone's input
    feature_dim: int
    layer3_module: Optional[str]  # Not useful in this repo. Remnant from my original codebase.


BACKBONES = {
    'swin': BackboneSpec(
        load=load_swin,
        transforms=VP_TRANSFORMS,
        feature_dim=768,
        layer3_module='layers.3',
    ),
    'signmatch': BackboneSpec(
        load=load_signmatch,
        transforms=SM_TRANSFORMS,
        feature_dim=512,
        layer3_module=None,
    ),
}
