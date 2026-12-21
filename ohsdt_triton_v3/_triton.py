"""Load the optional NVIDIA Triton backend when its build tools are available."""

import os
import sysconfig
from functools import cache
from importlib import import_module
from pathlib import Path
from subprocess import CalledProcessError

import torch


@cache
def _triton_ready(device_index):
    if torch.version.cuda is None or torch.cuda.get_device_capability(device_index) < (7, 5):
        return False

    include_dirs = [sysconfig.get_path("include")]
    for variable in ("CPATH", "C_INCLUDE_PATH"):
        include_dirs.extend(os.environ.get(variable, "").split(os.pathsep))
    if not any(path and (Path(path) / "Python.h").is_file() for path in include_dirs):
        return False

    try:
        from triton.runtime import driver

        return driver.active.get_current_target().backend == "cuda"
    except (ImportError, OSError, RuntimeError, AssertionError, CalledProcessError):
        # Driver initialization may build a C extension. The PyTorch paths
        # remain available when Triton or its host compiler cannot load.
        return False


@cache
def _kernel_module(module_name, package):
    return import_module(module_name, package)


def load_kernels(module_name, package, device):
    """Return a kernel module for the active CUDA device, if usable."""
    device = torch.device(device)
    if device.type != "cuda":
        return None
    current = torch.cuda.current_device()
    if device.index not in (None, current) or not _triton_ready(current):
        return None
    return _kernel_module(module_name, package)
