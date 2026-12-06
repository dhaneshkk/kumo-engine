# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from kumo_core.train.sam import SAM, build_sam, is_sam


def _quadratic(w: torch.Tensor) -> torch.Tensor:
    return (w**2).sum()


def test_sam_step_matches_closed_form() -> None:
    w = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    opt = SAM([w], base_optimizer=torch.optim.SGD, rho=0.5, lr=0.1)

    _quadratic(w).backward()

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = _quadratic(w)
        loss.backward()
        return loss

    opt.step(closure)

    # g = 2w, ||g|| = 10, e = rho * g / ||g|| = [0.3, 0.4]
    # SGD step uses g(w + e) = 2 * [3.3, 4.4] at the restored w.
    expected = torch.tensor([3.0, 4.0]) - 0.1 * 2 * torch.tensor([3.3, 4.4])
    assert torch.allclose(w.detach(), expected, atol=1e-6)
    assert 'e_w' not in opt.state[w]


def test_sam_restores_weights_between_steps() -> None:
    w = torch.nn.Parameter(torch.randn(5))
    w0 = w.detach().clone()
    opt = SAM([w], base_optimizer='SGD', rho=0.05, lr=0.0)
    _quadratic(w).backward()
    opt.first_step(zero_grad=True)
    assert not torch.allclose(w.detach(), w0)
    _quadratic(w).backward()
    opt.second_step()
    assert torch.allclose(w.detach(), w0)  # lr=0: only the restore applies.


def test_sam_perturbation_norm_equals_rho() -> None:
    w = torch.nn.Parameter(torch.randn(10))
    w0 = w.detach().clone()
    opt = SAM([w], base_optimizer='Adam', rho=0.2, lr=1e-3)
    _quadratic(w).backward()
    opt.first_step()
    assert torch.isclose((w.detach() - w0).norm(), torch.tensor(0.2),
                         atol=1e-5)


def test_sam_shares_param_groups_for_lr_schedulers() -> None:
    w = torch.nn.Parameter(torch.randn(3))
    opt = build_sam('SAM', [w], lr=0.01)
    assert isinstance(opt.base_optimizer, torch.optim.Adam)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
    _quadratic(w).backward()
    opt.step(lambda: _quadratic(w))
    sched.step()
    assert opt.base_optimizer.param_groups[0]['lr'] == pytest.approx(0.005)


def test_sam_state_dict_round_trip() -> None:
    w = torch.nn.Parameter(torch.randn(3))
    opt = build_sam('SAM', [w], lr=0.01)
    _quadratic(w).backward()

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = _quadratic(w)
        loss.backward()
        return loss

    opt.step(closure)
    state = opt.state_dict()
    opt2 = build_sam('SAM', [w], lr=0.01)
    opt2.load_state_dict(state)
    assert opt2.state_dict()['state'].keys() == state['state'].keys()


def test_asam_defaults_and_validation() -> None:
    w = torch.nn.Parameter(torch.randn(3))
    opt = build_sam('ASAM', [w], lr=0.01)
    assert opt.param_groups[0]['adaptive'] is True
    assert opt.param_groups[0]['rho'] == 0.5
    assert is_sam('sam') and is_sam('ASAM') and not is_sam('Adam')
    with pytest.raises(ValueError):
        SAM([w], rho=-1.0)
    with pytest.raises(RuntimeError):
        opt.step()


def test_sam_trains_a_model() -> None:
    torch.manual_seed(0)
    x = torch.randn(256, 4)
    y = (x @ torch.tensor([1.0, -2.0, 0.5, 3.0]) > 0).float()
    model = torch.nn.Linear(4, 1)
    opt = build_sam('SAM', model.parameters(), lr=0.05, rho=0.05)

    def loss_fn() -> torch.Tensor:
        return torch.nn.functional.binary_cross_entropy_with_logits(
            model(x).view(-1), y)

    initial = loss_fn().item()
    for _ in range(200):
        opt.zero_grad()
        loss_fn().backward()

        def closure() -> torch.Tensor:
            opt.zero_grad()
            loss = loss_fn()
            loss.backward()
            return loss

        opt.step(closure)
    assert loss_fn().item() < 0.5 * initial


@pytest.mark.filterwarnings(
    r'ignore:`isinstance\(treespec, LeafSpec\)` is deprecated:FutureWarning')
@pytest.mark.parametrize('optimizer', ['SAM', 'ASAM'])
def test_sam_in_lightning_training_step(optimizer: str) -> None:
    import pytorch_lightning as pl
    from kumoapi.task import TaskType

    from kumo_core.train.base_module import BaseLightningModule

    class Module(BaseLightningModule):
        def __init__(self) -> None:
            super().__init__(
                TaskType.BINARY_CLASSIFICATION,
                optimizer=optimizer,
                optimizer_kwargs=dict(lr=0.05),
                lr_scheduler=None,
                disable_eval_metrics=True,
            )
            self.lin = torch.nn.Linear(4, 1)
            self.num_train_steps = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x).view(-1)

        def common_step(self, batch):  # type: ignore[override]
            return None

        def train_step(self, batch, batch_idx):  # type: ignore[override]
            self.num_train_steps += 1
            x, y = batch
            return torch.nn.functional.binary_cross_entropy_with_logits(
                self(x), y)

        def evaluation_step(self, *args, **kwargs):  # type: ignore[override]
            return None

        def predict_step(self, *args, **kwargs):  # type: ignore[override]
            return None

    torch.manual_seed(0)
    x = torch.randn(128, 4)
    y = (x @ torch.tensor([1.0, -2.0, 0.5, 3.0]) > 0).float()
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, y), batch_size=32)

    module = Module()
    initial = torch.nn.functional.binary_cross_entropy_with_logits(
        module(x), y).item()
    trainer = pl.Trainer(max_epochs=20, accelerator='cpu', logger=False,
                         enable_checkpointing=False,
                         enable_progress_bar=False,
                         enable_model_summary=False)
    trainer.fit(module, train_dataloaders=loader)

    sam = module.optimizers().optimizer
    assert isinstance(sam, SAM)
    assert module.num_train_steps == 2 * 20 * 4  # Two passes per batch.
    assert trainer.global_step == 20 * 4  # One optimizer step per batch.
    final = torch.nn.functional.binary_cross_entropy_with_logits(
        module(x), y).item()
    assert final < 0.5 * initial
