#!/usr/bin/env python3
"""Prepare and load KITTI selection data using one shared config.yaml.

CLI: validate all inputs and make train/val index files.
Python: import make_dataloader or SelectionDataset for the next project block.
No source files or proposals are changed, copied, filtered, or normalized.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
from PIL import Image
import yaml

# === 1. Read configuration and train/validation split files ===

DEFAULT_CONFIG = Path(__file__).resolve().with_name('config.yaml')
PATH_KEYS = ('image_dir', 'depth_dir', 'label_dir', 'train_split_file',
             'val_split_file', 'prepared_dir')


def load_project_config(config_path=DEFAULT_CONFIG):
    """Read the one shared YAML and validate the experiment seed."""
    config_path = Path(config_path).expanduser()
    if not config_path.is_file():
        raise FileNotFoundError(f'Config file not found: {config_path}')
    with config_path.open('r', encoding='utf-8') as f:
        config = yaml.safe_load(f) or {}
    if not isinstance(config, dict):
        raise ValueError('config.yaml must contain a YAML mapping.')
    experiment = config.get('experiment')
    if not isinstance(experiment, dict):
        raise ValueError('Add experiment: with seed: 42 and deterministic: true to config.yaml.')
    seed = experiment.get('seed')
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**32 - 1:
        raise ValueError('experiment.seed must be an integer between 0 and 4294967295.')
    deterministic = experiment.get('deterministic', True)
    if not isinstance(deterministic, bool):
        raise ValueError('experiment.deterministic must be true or false.')
    return config


def load_data_config(config_path=DEFAULT_CONFIG):
    config = load_project_config(config_path)
    if not isinstance(config.get('data'), dict):
        raise ValueError('Add a data: section to config.yaml; see the supplied config.yaml.')
    section = config['data']
    paths = {}
    for key in PATH_KEYS:
        value = section.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'Config data.{key} must be a non-empty path.')
        # Relative paths follow the current working directory, like build_depth.py.
        paths[key] = str(Path(value).expanduser().resolve())
    p = section.get('expected_proposals', 50)
    if isinstance(p, bool) or not isinstance(p, int) or p < 1:
        raise ValueError('data.expected_proposals must be a positive integer.')
    loader = section.get('loader', {})
    if not isinstance(loader, dict):
        raise ValueError('data.loader must be a YAML mapping.')
    bs = loader.get('batch_size', 2)
    workers = loader.get('num_workers', 0)
    shuffle = loader.get('shuffle_train', True)
    if 'seed' in loader:
        raise ValueError('Remove data.loader.seed from config.yaml; use experiment.seed as the single seed.')
    for name, value, minimum in [('batch_size', bs, 1), ('num_workers', workers, 0)]:
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f'data.loader.{name} must be an integer >= {minimum}.')
    if not isinstance(shuffle, bool):
        raise ValueError('data.loader.shuffle_train must be true or false.')
    return {**paths, 'expected_proposals': p, 'seed': config['experiment']['seed'],
            'loader': {'batch_size': bs, 'num_workers': workers, 'shuffle_train': shuffle}}


def read_split(path):
    """Read 6-digit IDs, in file order; reject duplicates and malformed IDs."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Split file not found: {path}')
    ids, seen = [], set()
    for line_no, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        image_id = line.strip()
        if not image_id:
            continue
        if re.fullmatch(r'[0-9]{6}', image_id) is None:
            raise ValueError(f'{path}:{line_no}: expected a six-digit image ID, got {image_id!r}')
        if image_id in seen:
            raise ValueError(f'{path}:{line_no}: duplicate image ID {image_id}')
        seen.add(image_id)
        ids.append(image_id)
    if not ids:
        raise ValueError(f'No image IDs found in {path}')
    return ids


def get_splits(cfg):
    train = read_split(cfg['train_split_file'])
    val = read_split(cfg['val_split_file'])
    overlap = set(train) & set(val)
    if overlap:
        raise ValueError(f'Train and val overlap: {len(overlap)} IDs; examples: {sorted(overlap)[:5]}')
    return {'train': train, 'val': val}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def source_identity(cfg):
    """Identity of the sources relevant to preparation, not loader settings."""
    keys = ('image_dir', 'depth_dir', 'label_dir', 'train_split_file', 'val_split_file')
    return {**{key: cfg[key] for key in keys},
            'expected_proposals': cfg['expected_proposals'],
            'train_split_sha256': sha256_file(cfg['train_split_file']),
            'val_split_sha256': sha256_file(cfg['val_split_file'])}


# === 2. Validate the existing label NPZ format ===

# The field names and dimensions are from selection_dataset_with_uncertainty.
PRED_FIELDS = {
    'candidate_idx': (None,), 'pred_class': (None,), 'pred_score': (None,),
    'pred_box2d': (None, 4), 'pred_box3d': (None, 7),
    'depth_uncertainty_raw': (None,), 'car_logit_raw': (None,),
    'car_prob_from_logit': (None,), 'old_feature_row_idx': (None,),
    'max_iou3d': (None,), 'best_gt_idx': (None,),
}
GT_FIELDS = {
    'gt_original_idx': (None,), 'gt_box2d': (None, 4), 'gt_box3d': (None, 7),
    'gt_truncated': (None,), 'gt_occluded': (None,),
}
REQUIRED = set(PRED_FIELDS) | set(GT_FIELDS) | {'img_id', 'iou3d', 'iou2d'}


def read_and_check_label(path, image_id, expected):
    """Load all fields and verify shape/alignment, preserving their values."""
    with np.load(path, allow_pickle=False) as source:
        missing = REQUIRED.difference(source.files)
        if missing:
            raise ValueError(f'missing label fields: {sorted(missing)}')
        label = {key: source[key] for key in source.files}
    img_id = label['img_id']
    if img_id.shape != () or str(img_id.item()) != image_id:
        raise ValueError(f"label img_id is {img_id!r}, expected {image_id}")
    p = expected
    if label['gt_box2d'].ndim != 2 or label['gt_box2d'].shape[1] != 4:
        raise ValueError(f"gt_box2d has invalid shape {label['gt_box2d'].shape}")
    g = label['gt_box2d'].shape[0]
    for key, shape in PRED_FIELDS.items():
        expected_shape = tuple(p if n is None else n for n in shape)
        if label[key].shape != expected_shape:
            raise ValueError(f'{key}: shape {label[key].shape}, expected {expected_shape}')
    for key, shape in GT_FIELDS.items():
        expected_shape = tuple(g if n is None else n for n in shape)
        if label[key].shape != expected_shape:
            raise ValueError(f'{key}: shape {label[key].shape}, expected {expected_shape}')
    for key in ('iou3d', 'iou2d'):
        if label[key].shape != (g, p):
            raise ValueError(f'{key}: shape {label[key].shape}, expected {(g, p)}')
    if not np.issubdtype(label['candidate_idx'].dtype, np.integer) or not np.array_equal(label['candidate_idx'], np.arange(p)):
        raise ValueError('candidate_idx must preserve source order 0..P-1')
    if label['pred_class'].dtype.kind not in 'US':
        raise ValueError('pred_class must contain string class names')
    for key in REQUIRED - {'img_id', 'pred_class'}:
        if label[key].dtype.kind not in 'iuf' or not np.isfinite(label[key]).all():
            raise ValueError(f'{key} must contain finite numeric values')
    for key in ('iou3d', 'iou2d', 'max_iou3d', 'car_prob_from_logit'):
        arr = label[key]
        if (arr < 0).any() or (arr > 1).any():
            raise ValueError(f'{key} has values outside [0, 1]')
    for key in ('pred_box2d', 'gt_box2d'):
        boxes = label[key]
        if np.any(boxes[:, 2:] < boxes[:, :2]):
            raise ValueError(f'{key} has reversed coordinates')
    for key in ('pred_box3d', 'gt_box3d'):
        if np.any(label[key][:, 3:6] <= 0):
            raise ValueError(f'{key} has non-positive box dimensions')
    for key in ('best_gt_idx', 'gt_original_idx', 'gt_occluded', 'old_feature_row_idx'):
        if not np.issubdtype(label[key].dtype, np.integer):
            raise ValueError(f'{key} must contain integers')
    if not np.array_equal(np.sort(label['old_feature_row_idx']), np.arange(p)):
        raise ValueError('old_feature_row_idx must be a permutation of query indices 0..P-1')
    # Check summaries exactly follow the original builder's definition.
    best = np.full(p, -1, dtype=np.int32)
    maxima = np.zeros(p, dtype=np.float64)
    if g:
        arg = np.argmax(label['iou3d'], axis=0)
        maxima = label['iou3d'][arg, np.arange(p)]
        active = maxima > 0
        best[active] = arg[active]
    if not np.allclose(label['max_iou3d'], maxima, rtol=0, atol=1e-9):
        raise ValueError('max_iou3d does not match iou3d')
    if not np.array_equal(label['best_gt_idx'], best):
        raise ValueError('best_gt_idx does not match iou3d')
    return label


# === 3. Validate image, depth and label for one image ID ===

def check_one(cfg, split, image_id):
    image_path = Path(cfg['image_dir']) / f'{image_id}.png'
    depth_path = Path(cfg['depth_dir']) / f'{image_id}.npz'
    label_path = Path(cfg['label_dir']) / f'{image_id}.npz'
    for description, path in [('image', image_path), ('depth', depth_path), ('label', label_path)]:
        if not path.is_file():
            raise FileNotFoundError(f'missing {description}: {path}')
    with Image.open(image_path) as im:
        # Actually decode pixels rather than checking only the image header.
        rgb = np.asarray(im.convert('RGB'))
    h, w = rgb.shape[:2]
    with np.load(depth_path, allow_pickle=False) as data:
        if 'depth' not in data.files:
            raise ValueError(f"{depth_path}: missing 'depth'")
        depth = data['depth']
        if 'metadata_json' in data.files:
            metadata = json.loads(str(data['metadata_json'].item()))
            if metadata.get('image_id', image_id) != image_id:
                raise ValueError(f"depth metadata image_id {metadata.get('image_id')} != {image_id}")
    if depth.shape != (h, w) or depth.dtype != np.float32:
        raise ValueError(f'depth shape/dtype {depth.shape}/{depth.dtype}; expected {(h,w)}/float32')
    if not np.isfinite(depth).all() or (depth < 0).any():
        raise ValueError('depth contains non-finite or negative values')
    label = read_and_check_label(label_path, image_id, cfg['expected_proposals'])
    return {'image_id': image_id, 'split': split,
            'image_path': str(image_path), 'depth_path': str(depth_path), 'label_path': str(label_path),
            'image_height': h, 'image_width': w, 'num_proposals': cfg['expected_proposals'],
            'num_car_gt': int(label['gt_box3d'].shape[0])}


# === 4. Dataset and DataLoader for later project blocks ===

def collate_images(samples):
    """Keep image and GT dimensions intact; do not pad or stack implicitly."""
    return samples


class SelectionDataset:
    def __init__(self, split, config_path=DEFAULT_CONFIG):
        if split not in ('train', 'val'):
            raise ValueError("split must be 'train' or 'val'")
        self.cfg = load_data_config(config_path)
        self.split = split
        folder = Path(self.cfg['prepared_dir'])
        meta_path = folder / 'metadata.json'
        manifest_path = folder / f'{split}.jsonl'
        if not meta_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError(f'Prepared indexes not found in {folder}. Run prepare_data.py first.')
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        if meta.get('schema_version') != 1:
            raise ValueError('Unknown prepared-index schema version; rebuild indexes.')
        if meta.get('sources') != source_identity(self.cfg):
            raise ValueError('Data paths, split contents or expected_proposals changed. Re-run prepare_data.py --overwrite.')
        self.ids = get_splits(self.cfg)[split]
        self.records = []
        with manifest_path.open(encoding='utf-8') as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    raise ValueError(f'Empty index line: {manifest_path}:{line_no}')
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f'Invalid index line: {manifest_path}:{line_no}') from e
                if not isinstance(item, dict):
                    raise ValueError(f'Index entry is not a mapping: {manifest_path}:{line_no}')
                self.records.append(item)
        if len(self.records) != len(self.ids) or meta.get('counts', {}).get(split) != len(self.ids):
            raise ValueError(f'{split} index count does not match split file; rebuild indexes.')
        for expected_id, record in zip(self.ids, self.records):
            if record.get('image_id') != expected_id or record.get('split') != split:
                raise ValueError(f'{split} index IDs/order do not match split file; rebuild indexes.')
            for key, root_key, ext in [('image_path', 'image_dir', '.png'),
                                       ('depth_path', 'depth_dir', '.npz'),
                                       ('label_path', 'label_dir', '.npz')]:
                expected_path = str(Path(self.cfg[root_key]) / (expected_id + ext))
                if record.get(key) != expected_path:
                    raise ValueError(f'{split}/{expected_id}: {key} differs from configuration; rebuild indexes.')
            if record.get('num_proposals') != self.cfg['expected_proposals']:
                raise ValueError(f'{split}/{expected_id}: incorrect proposal count in index')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        rec = self.records[index]
        image_id = rec['image_id']
        with Image.open(rec['image_path']) as image:
            image_rgb = np.array(image.convert('RGB'), dtype=np.uint8, copy=True)
        h, w = image_rgb.shape[:2]
        if [h, w] != [rec['image_height'], rec['image_width']]:
            raise ValueError(f'{self.split}/{image_id}: image dimensions changed since preparation')
        with np.load(rec['depth_path'], allow_pickle=False) as source:
            if 'depth' not in source.files:
                raise ValueError(f'{self.split}/{image_id}: depth key is missing')
            depth = source['depth']
        if depth.shape != (h, w) or depth.dtype != np.float32 or not np.isfinite(depth).all() or (depth < 0).any():
            raise ValueError(f'{self.split}/{image_id}: invalid depth shape, dtype or values')
        label = read_and_check_label(rec['label_path'], image_id, self.cfg['expected_proposals'])
        return {'image_id': image_id, 'image_rgb': image_rgb, 'depth': depth, 'label': label}


def seed_worker(worker_id):
    """Derive a reproducible, distinct worker seed from PyTorch's worker seed."""
    import random
    import torch

    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_dataloader(split, config_path=DEFAULT_CONFIG):
    """Create one loader using experiment.seed and the shared YAML settings.

    Batch size is in images. GT data is for supervision/evaluation only; it
    must not be used as input to a future inference model.
    """
    import torch
    from torch.utils.data import DataLoader

    dataset = SelectionDataset(split, config_path)
    settings = dataset.cfg['loader']
    generator = torch.Generator()
    generator.manual_seed(dataset.cfg['seed'])
    return DataLoader(
        dataset,
        batch_size=settings['batch_size'],
        shuffle=(settings['shuffle_train'] if split == 'train' else False),
        num_workers=settings['num_workers'],
        collate_fn=collate_images,
        worker_init_fn=seed_worker,
        drop_last=False,
        generator=generator,
    )


# === 5. Command-line preparation and index creation ===

def prepare_datasets(config_path=DEFAULT_CONFIG, *, check_only=False, limit=None, overwrite=False):
    """Validate inputs and create indexes; also callable from train_test.py."""
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or not check_only):
        raise ValueError('limit must be positive and can only be used with check_only=True')
    cfg = load_data_config(config_path)
    splits = get_splits(cfg)
    for key in ('image_dir', 'depth_dir', 'label_dir'):
        if not Path(cfg[key]).is_dir():
            raise FileNotFoundError(f"{key} directory not found: {cfg[key]}")
    out = Path(cfg['prepared_dir'])
    for key in ('image_dir', 'depth_dir', 'label_dir'):
        if out == Path(cfg[key]):
            raise ValueError(f'prepared_dir must differ from {key}')
    names = ('train.jsonl', 'val.jsonl', 'metadata.json')
    if not check_only and not overwrite and any((out / name).exists() for name in names):
        raise FileExistsError(f'Index files already exist in {out}; use --overwrite to rebuild them.')
    records, errors = {}, []
    error_count = 0
    for split, ids in splits.items():
        selected = ids[:limit] if limit is not None else ids
        records[split] = []
        print(f'Checking {split}: {len(selected)} images', flush=True)
        for i, image_id in enumerate(selected, 1):
            try:
                records[split].append(check_one(cfg, split, image_id))
            except Exception as exc:
                error_count += 1
                if len(errors) < 20:
                    errors.append(f'{split}/{image_id}: {type(exc).__name__}: {exc}')
            if i % 25 == 0 or i == len(selected):
                print(f'\r{split}: {i}/{len(selected)} checked | errors: {error_count}    ', end='', flush=True)
        print('', flush=True)
    if error_count:
        for error in errors:
            print('ERROR:', error, file=sys.stderr)
        if error_count > len(errors):
            print(f'... plus {error_count - len(errors)} more errors.', file=sys.stderr)
        raise ValueError(f'{error_count} images failed validation; no index files were written.')
    if check_only:
        print('Check passed. No files were written.')
        return 0

    out.mkdir(parents=True, exist_ok=True)
    # All validation is complete before replacing any previous index.
    with tempfile.TemporaryDirectory(prefix='.prepare_', dir=out) as tmp:
        tmp = Path(tmp)
        for split in ('train', 'val'):
            with (tmp / f'{split}.jsonl').open('w', encoding='utf-8') as f:
                for row in records[split]:
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')
        metadata = {'schema_version': 1, 'sources': source_identity(cfg),
                    'counts': {s: len(records[s]) for s in ('train', 'val')},
                    'num_proposals_per_image': cfg['expected_proposals'],
                    'content': 'indexes only; source images, depth and labels are not copied'}
        (tmp / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        for name in names:
            os.replace(tmp / name, out / name)
    print(f"Done. train={len(records['train'])}, val={len(records['val'])}. Index files: {out}")
    return 0



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default=str(DEFAULT_CONFIG), help='Path to shared config.yaml')
    p.add_argument('--check-only', action='store_true', help='Validate without writing any files')
    p.add_argument('--limit', type=int, help='With --check-only, check at most this many images per split')
    p.add_argument('--overwrite', action='store_true', help='Replace previously prepared index files')
    args = p.parse_args()
    if args.limit is not None and (args.limit < 1 or not args.check_only):
        p.error('--limit must be positive and can only be used with --check-only')
    return prepare_datasets(args.config, check_only=args.check_only, limit=args.limit, overwrite=args.overwrite)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)
