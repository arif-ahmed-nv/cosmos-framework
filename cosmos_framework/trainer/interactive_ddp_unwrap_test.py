# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.trainer import interactive
from cosmos_framework.trainer.trainer import Trainer


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(("platform", "unwraps_bare_module"), [("win32", True), ("linux", False)])
def test_training_step_takes_a_bare_module_under_ddp_on_windows_only(
    monkeypatch: pytest.MonkeyPatch, platform: str, unwraps_bare_module: bool
) -> None:
    # On Windows parallel_model_wrapper returns the bare module at world_size==1, so the model
    # has no `.module` although the config says ddp. Everywhere else the unwrap is as on main.
    trainer = object.__new__(interactive.DistillationTrainer)
    trainer.config = SimpleNamespace(trainer=SimpleNamespace(distributed_parallelism="ddp"))
    trainer.model_ddp = torch.nn.Linear(1, 1)
    trainer.executor = SimpleNamespace()  # no training_step_closures: the base step runs
    monkeypatch.setattr(interactive.sys, "platform", platform)
    monkeypatch.setattr(Trainer, "training_step", lambda *args, **kwargs: "base-step")

    if unwraps_bare_module:
        assert trainer.training_step({}) == "base-step"
    else:
        with pytest.raises(AttributeError, match="module"):
            trainer.training_step({})
