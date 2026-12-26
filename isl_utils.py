""" This file contains utility functions that are used in the isl project """
import os
import os.path as osp

""" Definition of some file/directory paths that are used over and over again """
DATA_ROOT_ENV_VAR = 'ISL_ROOT'

def resolve_data_root () :
    """ Return the data root, an absolute directory path read from ISL_ROOT. """
    root = os.environ.get(DATA_ROOT_ENV_VAR)
    assert root is not None and root.strip() != '', \
        f'(resolve_data_root): {DATA_ROOT_ENV_VAR} is unset or empty. It must name the data ' \
        f'root, for example export {DATA_ROOT_ENV_VAR}=/data/every-sign-counts-root'
    root = osp.expanduser(root)
    assert osp.isabs(root), \
        f'(resolve_data_root): {DATA_ROOT_ENV_VAR}={root!r} must be an absolute path'
    assert osp.isdir(root), \
        f'(resolve_data_root): {DATA_ROOT_ENV_VAR}={root!r} is not a directory'
    return osp.normpath(root)

ROOT = resolve_data_root()
DW_POSE_DIR = osp.join(ROOT, "dw_pose")
METADATA_DIR = osp.join(ROOT, "metadata")
CHECKPOINT_DIR = osp.join(ROOT, "checkpoints")          # the two pretrained backbone files

def hash_to_pose_path (pose_hash) :
    """ Return the DWPose safetensors path for a video hash, without fetching anything. """
    assert isinstance(pose_hash, str) and pose_hash, \
        f'(hash_to_pose_path): expected a non-empty hash string, got {pose_hash!r}'
    return osp.join(DW_POSE_DIR, f'{pose_hash}.safetensors')
