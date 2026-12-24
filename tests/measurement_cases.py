"""Synthetic panels and alternating endpoints for the two measurement formats."""

import hashlib
from dataclasses import replace

import torch

from relu_jump.diagnostics.cases import smoke_cases
from relu_jump.experiments.training import DatasetBatch

SALT = "hesse-relu-v2-coverage-calibration-01"


def _panel(case, labels, ids):
    """Repeat a case input for the supplied probe labels and original row IDs."""
    x = case.x.repeat(len(labels), 1)
    y = torch.tensor(labels, dtype=torch.long)
    return DatasetBatch(x[:0], y[:0], x, y, ids)


def paired_inputs(case, *, labels=None, copies=1):
    """Build paired-meter inputs with alternating weights and distinct checkpoints."""
    labels = [case.label] if labels is None else labels
    ids = tuple(100 + 7 * i for i in range(len(labels)))
    data = _panel(case, labels, ids)

    even = case.u0, case.v0, case.head0
    odd = case.u1, case.v1, case.head1
    states = {}

    for i in range(copies + 1):
        checksum = hashlib.sha256(f"checkpoint-{i}".encode()).hexdigest()
        states[72 + i] = (*(even if i % 2 == 0 else odd), checksum)

    args = dict(data=data, states=states, seed=8999, salt=SALT)
    return dict(**args, dataset="synthetic", architecture="A", binding_id="1" * 64)


def spectral_inputs(case, *, arch="A", labels=None, skips=(None, None), copies=1):
    """Build spectral inputs with alternating weights and optional endpoint skips."""
    labels = labels or [case.label]
    ids = tuple(101 + 3 * i for i in range(len(labels)))
    data = _panel(case, labels, ids)

    even = case.u0, case.v0, case.head0, skips[0]
    odd = case.u1, case.v1, case.head1, skips[1]
    states = {}

    for i in range(copies + 1):
        checksum = hashlib.sha256(str(i).encode()).hexdigest()
        states[70 + i] = (*(even if i % 2 == 0 else odd), checksum)

    args = dict(data=data, states=states, seed=8989, salt=SALT)
    return dict(**args, dataset="synthetic", architecture=arch, binding_id="8" * 64)


def active_case(alpha=-0.5):
    """Place active units on noncontiguous axes with a prescribed signed alpha."""
    c = smoke_cases()["nonzero_residual"]
    tensor = c.x.new_tensor
    u = tensor([[0, 1], [0, -2], [0, 3], [0, 4], [0, -1]])

    v = u.new_zeros((2, 6))
    v[0, -1] = 1
    v[1, -1] = -1
    w = v.clone()
    w[1, -1] = 1

    a = tensor([[0, -2 * alpha, 0], [0, 0, 0]])
    return replace(c, x=tensor([2]), u0=u, u1=u, v0=v, v1=w, head0=a, head1=a, label=0)
