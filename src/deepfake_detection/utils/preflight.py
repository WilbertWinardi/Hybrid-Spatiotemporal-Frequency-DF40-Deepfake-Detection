"""Fail-fast checks for assets that live outside the Python package."""
from __future__ import annotations

import os

# `external/f3net.py::get_xcep_state_dict` resolves this path relative to the
# current working directory, so it is part of the model's construction
# contract and cannot be relocated without editing third-party code.
XCEPTION_WEIGHTS_PATH = os.path.join("pretrained", "xception-b5690688.pth")


def check_pretrained_weights(path: str = XCEPTION_WEIGHTS_PATH) -> None:
    """Raise a descriptive error if the Xception ImageNet weights are missing.

    Without this check, a missing file surfaces as a bare ``FileNotFoundError``
    from deep inside `F3Net.__init__`, after the dataset index has already
    been scanned, which wastes minutes on a hosted runtime.

    Raises:
        FileNotFoundError: If `path` does not exist relative to the current
            working directory.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Pretrained Xception weights not found at '{os.path.abspath(path)}'. "
            "Place xception-b5690688.pth under ./pretrained/ and run the script "
            "from the repository root (see external/README.md)."
        )
