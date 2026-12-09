# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import importlib.util
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_SOURCE = Path(__file__).with_name("rotary_cape.py")


def _load_without_triton(monkeypatch: pytest.MonkeyPatch, platform: str):
    """Execute rotary_cape.py as a standalone module with triton unimportable."""
    monkeypatch.setitem(sys.modules, "triton", None)
    monkeypatch.setattr(sys, "platform", platform)
    spec = importlib.util.spec_from_file_location("_rotary_cape_without_triton", _SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_missing_triton_is_an_import_error_off_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ImportError):
        _load_without_triton(monkeypatch, "linux")


def test_windows_stub_imports_and_fails_loudly_at_kernel_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_without_triton(monkeypatch, "win32")
    kernels = [value for value in vars(module).values() if type(value).__name__ == "_KernelUnavailable"]
    assert kernels, "the @triton.jit kernel must be replaced by the stand-in"
    # Kernels are launched as kernel[grid](...): the subscript must raise the explanation.
    with pytest.raises(RuntimeError, match="Triton is unavailable"):
        kernels[0][(1,)]
    with pytest.raises(RuntimeError, match="Triton is unavailable"):
        kernels[0]()
