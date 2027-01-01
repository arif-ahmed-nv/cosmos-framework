# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""DCP checkpoint cases for platforms without the POSIX primitives, such as Windows.

Each test simulates the missing primitive, so it runs on every platform. The cases live apart from
``dcp_test.py`` because they share nothing with its fixtures.
"""

from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import torch

from cosmos_framework.checkpoint import dcp as dcp_module

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_staging_check_is_skipped_where_statvfs_does_not_exist(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows has no os.statvfs and no /dev/shm; the check must return instead of raising."""
    monkeypatch.delattr(dcp_module.os, "statvfs", raising=False)
    dcp_module._check_staging_shared_memory({"model": (torch.empty(4), "model")})


def test_storage_writer_stages_serially_on_windows(tmp_path: Path) -> None:
    handler = object.__new__(dcp_module.DistributedCheckpointer)
    handler.save_to_object_store = None
    # Hold the other reasons for the serial writer off, so that only the platform decides.
    with (
        mock.patch.object(dcp_module.dist, "is_initialized", return_value=False),
        mock.patch.object(dcp_module.torch.cuda, "is_initialized", return_value=True),
    ):
        with mock.patch.object(dcp_module.sys, "platform", "win32"):
            assert handler.get_storage_writer(str(tmp_path)).per_thread_copy_ahead == 0
        with mock.patch.object(dcp_module.sys, "platform", "linux"):
            assert handler.get_storage_writer(str(tmp_path)).per_thread_copy_ahead > 0


def test_latest_checkpoint_pointer_is_written_where_directories_cannot_be_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows has no os.O_DIRECTORY and cannot os.open a directory; the pointer must still be replaced."""
    checkpointer = object.__new__(dcp_module.DistributedCheckpointer)
    checkpointer._local_dirname = str(tmp_path / "checkpoints")  # save_dirname resolves to it without an object store
    checkpointer.save_to_object_store = False
    pointer = Path(checkpointer.save_dirname) / "latest_checkpoint.txt"
    real_open = dcp_module.os.open

    def refuse_directories(path: str, flags: int, *args: Any, **kwargs: Any) -> int:
        if Path(path).is_dir():
            raise PermissionError(13, "Permission denied", path)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.delattr(dcp_module.os, "O_DIRECTORY", raising=False)
    monkeypatch.setattr(dcp_module.os, "open", refuse_directories)
    checkpointer._write_latest_checkpoint_file("iter_000000010")
    checkpointer._write_latest_checkpoint_file("iter_000000020")
    assert pointer.read_text(encoding="utf-8") == "iter_000000020\n"
    assert list(pointer.parent.iterdir()) == [pointer]
