import importlib
import os.path as osp

from omegaconf import DictConfig, ListConfig, OmegaConf

CONFIG_SECTIONS = ('model', 'data', 'training')
TARGET_ENTRY_KEYS = ('target', 'params')
RUN_CONFIG_NAME = 'config.yaml'

LEGACY_DEFAULTS = {
    'backbone': 'swin',
    'use_gradient_checkpointing': 0,
    'finetune_swin_backbone': 0,
    'finetune_full_backbone': 0,
    'label_smoothing': 0.0,
    'inbatch_ce_weight': 0.0,
    'inbatch_ce_tau': 0.07,
    'num_frames': 16,
    'frame_size': 256,
    'annotation_file': None,
    'neg_same_vid_prob': 0.0,
    'sublocalization_json': '',
    'use_hash_keyed_dataset': 0,
    'use_all_data': 0,
    'train_pct': 100,
    'use_wlasl': 0,
    'wlasl_label_filter': 'all',
    'use_fdmse': 0,
    'use_mocap_rendered': 0,
}


def check_target_entry (entry, where) :
    """Fail unless entry is a mapping with exactly a dotted-path target and a params mapping."""
    assert isinstance(entry, DictConfig), \
        f'(check_target_entry): {where} must be a mapping of target and params, got {type(entry).__name__}'
    assert set(entry.keys()) == set(TARGET_ENTRY_KEYS), \
        f'(check_target_entry): {where} has keys {sorted(entry.keys())}, expected {sorted(TARGET_ENTRY_KEYS)}'
    assert isinstance(entry.target, str) and '.' in entry.target, \
        f'(check_target_entry): {where}.target must be a dotted class path, got {entry.target!r}'
    assert isinstance(entry.params, DictConfig), \
        f'(check_target_entry): {where}.params must be a mapping (write {{}} for none), got {type(entry.params).__name__}'


def load_config (path) :
    """Read a yaml config, check its three sections and the model's target entry, and lock it in struct mode."""
    assert osp.isfile(path), f'(load_config): {path!r} is not a file'
    config = OmegaConf.load(path)
    assert isinstance(config, DictConfig), f'(load_config): {path!r} is not a yaml mapping'
    assert set(config.keys()) == set(CONFIG_SECTIONS), \
        f'(load_config): {path!r} has sections {sorted(config.keys())}, expected {sorted(CONFIG_SECTIONS)}'
    check_target_entry(config.model, 'model')
    assert isinstance(config.data.params.phases, ListConfig), \
        f'(load_config): data.params.phases must be a list of round names, got {type(config.data.params.phases).__name__}'
    assert isinstance(config.training.max_steps, int), \
        f'(load_config): training.max_steps must be an integer, got {config.training.max_steps!r}'
    OmegaConf.set_struct(config, True)
    return config


def get_obj_from_str (target) :
    """Import a dotted path such as models.classifiers.build_recognition_module and return the object it names."""
    module_path, _, name = target.rpartition('.')
    assert module_path != '', f'(get_obj_from_str): target {target!r} must be a dotted path, module then name'
    module = importlib.import_module(module_path)
    assert hasattr(module, name), f'(get_obj_from_str): module {module_path!r} has no attribute {name!r}'
    return getattr(module, name)


def instantiate_from_config (entry) :
    """Build entry.target with entry.params as its only argument."""
    check_target_entry(entry, 'entry')
    return get_obj_from_str(entry.target)(entry.params)


def load_run_config (expt_dir) :
    """Return the config of the released run in expt_dir: its config.yaml, read and checked by load_config."""
    return load_config(osp.join(expt_dir, RUN_CONFIG_NAME))
