"""Readout heads: map molecule embeddings [batch, in_dim] to predictions [batch, n_targets].

To add a head, write a class taking (in_dim, n_targets, **options), register it in
READOUTS and add conf/readout/<name>.yaml. Use it with e.g. readout=<name>."""
from torch import nn


class LinearReadout(nn.Module):
    def __init__(self, in_dim, n_targets):
        super().__init__()
        self.linear = nn.Linear(in_dim, n_targets)

    def forward(self, x):
        return self.linear(x)


class MLPReadout(nn.Module):
    """num_layers Linear layers (including the output layer) with ReLU and dropout."""

    def __init__(self, in_dim, n_targets, hidden_dim=512, num_layers=3, dropout=0.1):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * (num_layers - 1)
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout)]
        self.mlp = nn.Sequential(*layers, nn.Linear(dims[-1], n_targets))

    def forward(self, x):
        return self.mlp(x)


class NormMLPReadout(nn.Module):
    # MLPReadout + Input normalization with LayerNorm on the input.
    # Keep hidden_dim/num_layers/dropout equal to thetuned 'mlp' values when comparing.

    def __init__(self, in_dim, n_targets, hidden_dim=512, num_layers=3, dropout=0.1):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * (num_layers - 1)
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout)]
        self.mlp = nn.Sequential(nn.LayerNorm(in_dim), *layers, nn.Linear(dims[-1], n_targets))

    def forward(self, x):
        return self.mlp(x)


class LowRankReadout(nn.Module):
    # No hidden non linearity, sort of between linear and MLP
    # Should test if low rank linear map of embedding is enough
    # Linear map constrained to rank <= rank: in_dim -> rank -> n_targets, no nonlinearity.

    def __init__(self, in_dim, n_targets, rank=64, dropout=0.0, norm=False):
        super().__init__()
        layers = [nn.LayerNorm(in_dim)] if norm else []
        layers += [nn.Linear(in_dim, rank, bias=False)]
        if dropout:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(rank, n_targets))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


READOUTS = {'linear': LinearReadout, 'mlp': MLPReadout, 'norm_mlp': NormMLPReadout, 'lowrank': LowRankReadout}


def build_readout(cfg, in_dim, n_targets):
    options = {k: v for k, v in cfg.items() if k != 'type'}
    return READOUTS[cfg.type](in_dim, n_targets, **options)
