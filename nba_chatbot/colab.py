"""Helpers para Colab: detectar entorno, device y persistencia en Google Drive.

Funciones principales
---------------------
- :func:`is_colab`        detecta si el codigo corre dentro de Google Colab
- :func:`detect_device`   devuelve "cuda" / "mps" / "cpu" segun lo disponible
- :func:`mount_drive`     monta Google Drive (no-op fuera de Colab)
- :func:`drive_path`      devuelve un Path dentro de Drive, creando carpetas

Uso tipico (en una celda del notebook):

    >>> from nba_chatbot.colab import detect_device, drive_path
    >>> device = detect_device()                   # 'cuda' en T4
    >>> persist = drive_path("MUCSI/nba_chatbot/chroma_db")
    >>> from nba_chatbot.indexing import ChromaConfig
    >>> cfg = ChromaConfig(persist_dir=persist, device=device)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional


COLAB_DEFAULT_MOUNT = "/content/drive"


def is_colab() -> bool:
    """True si el interprete corre en Google Colab."""
    if "google.colab" in sys.modules:
        return True
    try:
        import google.colab  # type: ignore  # noqa: F401

        return True
    except ImportError:
        return False


def detect_device() -> str:
    """Devuelve el mejor device disponible para PyTorch.

    Returns
    -------
    str
        ``"cuda"`` si hay GPU NVIDIA, ``"mps"`` si Apple Silicon, ``"cpu"`` si no.
    """
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def describe_device(device: Optional[str] = None) -> str:
    """Devuelve una descripcion legible del device (con nombre de GPU si aplica)."""
    device = device or detect_device()
    if device == "cuda":
        try:
            import torch  # type: ignore

            name = torch.cuda.get_device_name(0)
            mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            return f"cuda ({name}, {mem_gb:.1f} GB)"
        except Exception:
            return "cuda"
    if device == "mps":
        return "mps (Apple Silicon)"
    return "cpu"


def mount_drive(mount_point: str = COLAB_DEFAULT_MOUNT) -> bool:
    """Monta Google Drive en ``mount_point`` (solo en Colab).

    Returns
    -------
    bool
        True si el montaje (o re-uso del montaje previo) fue exitoso, False si
        no estamos en Colab.
    """
    if not is_colab():
        return False
    if Path(mount_point).joinpath("MyDrive").exists():
        # ya montado en una celda previa
        return True
    from google.colab import drive  # type: ignore

    drive.mount(mount_point)
    return True


def drive_path(
    subpath: str,
    mount_point: str = COLAB_DEFAULT_MOUNT,
    create: bool = True,
) -> Path:
    """Devuelve un ``Path`` dentro de MyDrive, montando si hace falta.

    Parameters
    ----------
    subpath : str
        Ruta relativa dentro de ``MyDrive`` (p. ej. ``"MUCSI/nba_chatbot/chroma_db"``).
    mount_point : str
        Punto de montaje (por defecto ``/content/drive``).
    create : bool
        Si True (por defecto), crea la carpeta si no existe.

    Notas
    -----
    Fuera de Colab, devuelve ``Path("./") / subpath`` para que el codigo siga
    siendo portable (escribir en local en vez de en Drive).
    """
    if is_colab():
        mount_drive(mount_point)
        base = Path(mount_point) / "MyDrive" / subpath
    else:
        base = Path.cwd() / subpath

    if create:
        base.mkdir(parents=True, exist_ok=True)
    return base


def setup_environment(verbose: bool = True) -> dict:
    """Resumen del entorno (Colab si/no, device, paths recomendados).

    Devuelve un dict con la informacion para que pueda imprimirse o pasarse a
    una celda de configuracion.
    """
    info = {
        "is_colab": is_colab(),
        "device": detect_device(),
        "device_description": describe_device(),
        "cwd": str(Path.cwd()),
    }
    if verbose:
        for k, v in info.items():
            print(f"{k}: {v}")
    return info
