from __future__ import annotations

import os
import shlex
from pathlib import Path

import modal


LOCAL_PROJECT_ROOT = Path(__file__).resolve().parents[1]
REMOTE_PROJECT_ROOT = Path("/root/default_proj")
REMOTE_VOLUME_ROOT = Path("/vol")
REMOTE_REQUIREMENTS_PATH = REMOTE_PROJECT_ROOT / "modal_requirements.txt"
GPU_CONFIG = os.environ.get("MODAL_GPU", "H200")
TIMEOUT_SECONDS = int(os.environ.get("MODAL_TIMEOUT_SECONDS", "86400"))
STARTUP_TIMEOUT_SECONDS = int(os.environ.get("MODAL_STARTUP_TIMEOUT_SECONDS", "1800"))
CPU_COUNT = int(os.environ.get("MODAL_CPU_COUNT", "8"))
VOLUME_NAME = os.environ.get("MODAL_VOLUME_NAME", "default-proj-training")
PIP_EXTRA_INDEX_URL = os.environ.get(
    "MODAL_PIP_EXTRA_INDEX_URL", "https://download.pytorch.org/whl/cu128"
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def secrets() -> list[modal.Secret]:
    return [
        modal.Secret.from_name("wandb"),
        modal.Secret.from_name("wandb-entity"),
        modal.Secret.from_name("hf-secret"),
    ]


def image():
    return (
        modal.Image.debian_slim(python_version="3.11")
        .add_local_dir(
            str(LOCAL_PROJECT_ROOT),
            remote_path=str(REMOTE_PROJECT_ROOT),
            copy=True,
            ignore=[
                ".git/**",
                ".venv/**",
                "__pycache__/**",
                "**/__pycache__/**",
                ".pytest_cache/**",
                "wandb/**",
            ],
        )
        .run_commands(
            (
                f"cd {shlex.quote(str(REMOTE_PROJECT_ROOT))} && "
                "python -m pip install --upgrade pip==25.3 setuptools==80.10.2 wheel==0.46.3"
            ),
            (
                f"cd {shlex.quote(str(REMOTE_PROJECT_ROOT))} && "
                "python -m pip install "
                f"--extra-index-url {shlex.quote(PIP_EXTRA_INDEX_URL)} "
                f"-r {shlex.quote(str(REMOTE_REQUIREMENTS_PATH))}"
            ),
            f"cd {shlex.quote(str(REMOTE_PROJECT_ROOT))} && python -m pip install --no-deps -e .",
        )
    )


def function_kwargs():
    return {
        "image": image(),
        "gpu": GPU_CONFIG,
        "cpu": CPU_COUNT,
        "timeout": TIMEOUT_SECONDS,
        "startup_timeout": STARTUP_TIMEOUT_SECONDS,
        "volumes": {str(REMOTE_VOLUME_ROOT): volume},
        "secrets": secrets(),
    }
