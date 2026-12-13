"""Readout head on cached frozen Atom-JEPA embeddings 

Same interface as models/atom_jepa.py, but the encoder is gone: features are read
from the cache, so a run takes seconds instead of hours. Pooled features only;
model.layer picks which cached layer to use (0 = "last", the default representation).
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from models.readouts import build_readout


class Cached(Dataset):
    def __init__(self, frame, features, index, targets):
        self.keys = frame.key.tolist()
        self.features = features
        self.index = index
        self.y = frame.reindex(columns=targets).to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        return {'x': self.features[self.index[self.keys[i]]],
                'y': torch.tensor(self.y[i])}


class CachedJEPAModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
        cache = Path(cfg.get('cache', data_dir / 'cache'))
        manifest = json.loads((cache / 'manifest.json').read_text())
        layer = cfg.get('layer', 0)
        if not 0 <= layer < len(manifest['layers']):
            raise ValueError(f'layer {layer} not in cached layers {manifest["layers"]}')

        pooled = np.load(cache / 'pooled.npy')[:, layer]          # [n_molecules, dim]
        keys = json.loads((cache / 'keys.json').read_text())
        self._device = torch.device(device)
        self.features = torch.from_numpy(pooled).to(self._device)  # ~6 MB, keep it on the GPU
        self.index = {k: i for i, k in enumerate(keys)}
        self.cfg = cfg
        self.readout = build_readout(readout, pooled.shape[1], n_targets).to(self._device)
        print(f'[cache] {cache} layer={manifest["layers"][layer]} '
              f'dim={pooled.shape[1]} molecules={len(keys)}', flush=True)

    @property
    def device(self):
        return self._device

    def fit_preprocessing(self, train):
        pass

    def loader(self, frame, targets, batch_size, shuffle=False):
        missing = set(frame.key) - self.index.keys()
        if missing:
            raise KeyError(f'{len(missing)} molecules not in the cache, e.g. {next(iter(missing))}')
        return DataLoader(Cached(frame, self.features, self.index, targets),
                          batch_size=batch_size, shuffle=shuffle, num_workers=0)

    def param_groups(self):
        return [{'params': list(self.readout.parameters()), 'lr': self.cfg.readout_lr}]

    def forward(self, batch):
        return self.readout(batch['x'].to(self._device))
