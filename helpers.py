import torch
import json
import os.path as osp
import os
import tempfile

import isl_utils as iu
from safetensors import safe_open
from safetensors.torch import load_file

CHECKPOINT_DIR = iu.CHECKPOINT_DIR

def write_json_atomic(path, obj):
    """Write obj as JSON to path through a temp file in the same directory"""
    fd, tmp = tempfile.mkstemp(dir=osp.dirname(osp.abspath(path)), suffix='.json.tmp')
    with os.fdopen(fd, 'w') as fp:
        json.dump(obj, fp, indent=2)
    os.replace(tmp, path)

class EmptyKeypointSide(Exception):
    """ Raised when no model input can be built for a window. Video inputs, the only kind in this repository, never raise it """

def load_model(expt_log_dir, query_step=None, enable_bfloat16=False):
    from config_utils import get_obj_from_str, load_run_config

    config = load_run_config(expt_log_dir)
    model_cls = get_obj_from_str(config.model.target)

    weights_path = osp.join(expt_log_dir, 'checkpoints', 'last.safetensors')
    assert osp.isfile(weights_path), f'(load_model): {weights_path} is not a file'
    with safe_open(weights_path, 'pt') as fp:
        global_step = int(fp.metadata()['global_step'])
    assert query_step is None or query_step == global_step, \
        f'(load_model): {weights_path} is at step {global_step}, not at query_step {query_step}'
    print(f'(load_model): loading {weights_path} at step {global_step}')

    model = model_cls(config.model.params)
    model.load_state_dict(load_file(weights_path))

    if enable_bfloat16:
        model = model.to(torch.bfloat16)

    return model
