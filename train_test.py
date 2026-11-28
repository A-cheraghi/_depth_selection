#!/usr/bin/env python3
"""Main entry point for the box-selection project.

Currently implemented: read the shared configuration, initialize the random
seed, prepare/check the data indexes if needed, and inspect both DataLoaders.
The backbone, selection network, loss, training and evaluation are not yet
implemented. Train/test modes therefore fail explicitly rather than pretending
that a model was trained or evaluated.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import random
import sys

import numpy as np

from prepare_data import (
    DEFAULT_CONFIG,
    load_data_config,
    load_project_config,
    make_dataloader,
    prepare_datasets,
)


def set_random_seed(seed, deterministic=True):
    """Initialize the main process once, before loaders or model construction.

    DataLoader workers are separately seeded from this seed by prepare_data.py.
    Determinism improves repeatability in a fixed environment; it does not
    guarantee identical results across different PyTorch/CUDA/GPU versions.
    """
    # cuBLAS requires this environment variable before CUDA initialization.
    if deterministic:
        value = os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        if value not in (':4096:8', ':16:8'):
            raise ValueError('For deterministic CUDA, CUBLAS_WORKSPACE_CONFIG must be :4096:8 or :16:8.')
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)
    return torch


def ensure_data_indexes(config_path):
    """Build indexes only if all are absent. Never overwrite existing indexes."""
    cfg = load_data_config(config_path)
    folder = Path(cfg['prepared_dir'])
    paths = [folder / name for name in ('train.jsonl', 'val.jsonl', 'metadata.json')]
    existing = [path.exists() for path in paths]
    if not any(existing):
        print('Data indexes not found; validating data and preparing indexes...', flush=True)
        prepare_datasets(config_path)
    elif not all(existing):
        raise RuntimeError(
            f'Only some data index files exist in {folder}. '
            'Inspect them and rebuild explicitly with prepare_data.py --overwrite.'
        )
    else:
        print(f'Using existing data indexes: {folder}', flush=True)


def create_data_loaders(config_path):
    """Connect the data module; each loader returns batches of full images."""
    ensure_data_indexes(config_path)
    train_loader = make_dataloader('train', config_path)
    val_loader = make_dataloader('val', config_path)
    return train_loader, val_loader


def show_first_batch(name, loader):
    """Inspect one batch, without training or changing any source data."""
    batch = next(iter(loader))
    print(f'{name}: images={len(loader.dataset)}, first batch has {len(batch)} image(s)', flush=True)
    for sample in batch:
        labels = sample['label']
        print(
            f"  {sample['image_id']}: RGB={sample['image_rgb'].shape} "
            f"depth={sample['depth'].shape} proposals={labels['pred_box3d'].shape[0]} "
            f"Car GT={labels['gt_box3d'].shape[0]}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(DEFAULT_CONFIG), help='Path to shared config.yaml')
    parser.add_argument('--mode', choices=['inspect_data', 'train', 'test'],
                        help='Override experiment.mode from YAML')
    args = parser.parse_args()

    # 1. Read configuration and initialize the seed in this one process.
    config_path = Path(args.config).expanduser().resolve()
    config = load_project_config(config_path)
    experiment = config['experiment']
    mode = args.mode or experiment.get('mode', 'inspect_data')
    if mode not in ('inspect_data', 'train', 'test'):
        raise ValueError('experiment.mode must be inspect_data, train, or test.')
    seed = experiment['seed']
    deterministic = experiment.get('deterministic', True)
    torch = set_random_seed(seed, deterministic)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Mode: {mode} | Seed: {seed} | Deterministic: {deterministic} | Device: {device}', flush=True)

    # Training/testing must not appear to succeed until those blocks exist.
    if mode in ('train', 'test'):
        print(f"ERROR: '{mode}' is not implemented yet. No model was trained or evaluated.",
              file=sys.stderr, flush=True)
        return 2

    # 2. Invoke the data module and use its output.
    train_loader, val_loader = create_data_loaders(config_path)
    show_first_batch('Train', train_loader)
    show_first_batch('Validation', val_loader)

    # 3. Future: import and construct backbone -> transformer -> MLP.
    # 4. Future: train/evaluate the model and save results/checkpoints.
    print('Data inspection complete. Model/training/testing are not implemented yet.', flush=True)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)
