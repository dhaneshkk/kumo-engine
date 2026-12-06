# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sharpness-Aware Minimization (Foret et al., 2021) and ASAM (Kwon et al.,
2021) as a wrapper around any ``torch.optim`` optimizer.

One SAM update needs two gradients at the same batch:

1. ``first_step()``: with gradients of the loss at ``w``, move to
   ``w + e(w)``, where ``e(w) = rho * g / ||g||``.
2. Recompute the loss and gradients at ``w + e(w)``.
3. ``second_step()``: restore ``w`` and apply the base optimizer with the
   perturbed gradients.

``step(closure)`` runs all three when given a closure that recomputes the loss
with gradients enabled.
"""
from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import Tensor
from torch.optim import Optimizer


class SAM(Optimizer):
    r"""Sharpness-Aware Minimization wrapper.

    Args:
        params: Parameters or parameter groups to optimize.
        base_optimizer: Optimizer class or name resolvable by
            :func:`torch_geometric.nn.resolver.optimizer_resolver`.
        rho: Neighborhood radius. Must be non-negative.
        adaptive: Use ASAM's element-wise scaling by ``|w|``.
        **kwargs: Keyword arguments for the base optimizer.
    """
    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[dict[str, Any]],
        base_optimizer: type[Optimizer] | str = 'Adam',
        rho: float = 0.05,
        adaptive: bool = False,
        **kwargs: Any,
    ) -> None:
        if rho < 0.0:
            raise ValueError(f"Invalid rho={rho}; it must be non-negative.")

        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super().__init__(params, defaults)

        if isinstance(base_optimizer, str):
            if base_optimizer.lower() == 'sam':
                raise ValueError("SAM cannot wrap itself.")
            from torch_geometric.nn.resolver import optimizer_resolver
            self.base_optimizer = optimizer_resolver(
                base_optimizer, params=self.param_groups, **kwargs)
        else:
            self.base_optimizer = base_optimizer(self.param_groups, **kwargs)

        # Share groups so LR schedulers and state loading see one view:
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def _grad_norm(self) -> Tensor:
        norms = []
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                scale = p.abs() if group['adaptive'] else 1.0
                norms.append((scale * p.grad).norm(p=2))
        if len(norms) == 0:
            return torch.tensor(0.0)
        device = norms[0].device
        return torch.stack([n.to(device) for n in norms]).norm(p=2)

    @torch.no_grad()
    def first_step(self, zero_grad: bool = False) -> None:
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group['rho'] / (grad_norm + 1e-12)
            for p in group['params']:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("SAM needs dense gradients.")
                e_w = p.grad * scale.to(p)
                if group['adaptive']:
                    e_w = e_w * p.pow(2)
                p.add_(e_w)
                self.state[p]['e_w'] = e_w
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad: bool = False) -> None:
        for group in self.param_groups:
            for p in group['params']:
                e_w = self.state[p].pop('e_w', None)
                if e_w is not None:
                    p.sub_(e_w)
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    def step(  # type: ignore[override]
        self,
        closure: Callable[[], Tensor] | None = None,
    ) -> Tensor | None:
        if closure is None:
            raise RuntimeError(
                "SAM.step() needs a closure that recomputes the loss; call "
                "first_step() and second_step() for manual control.")
        closure = torch.enable_grad()(closure)
        self.first_step(zero_grad=True)
        loss = closure()
        self.second_step()
        return loss

    def state_dict(self) -> dict[str, Any]:
        return self.base_optimizer.state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.base_optimizer.load_state_dict(state_dict)
        self.param_groups = self.base_optimizer.param_groups


def is_sam(name: str | None) -> bool:
    return name is not None and name.lower() in {'sam', 'asam'}


def build_sam(
    name: str,
    params: Iterable[Tensor],
    **kwargs: Any,
) -> SAM:
    """Builds SAM, or ASAM when ``name`` is ``'asam'``. ``kwargs`` may hold
    ``base_optimizer`` (default ``'Adam'``), ``rho`` and base optimizer
    arguments such as ``lr``."""
    kwargs = dict(kwargs)
    if name.lower() == 'asam':
        kwargs.setdefault('adaptive', True)
        kwargs.setdefault('rho', 0.5)
    return SAM(params, **kwargs)
