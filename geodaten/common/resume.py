"""Request-scoped checkpoints for completed download units and partial transfers."""

from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
import os
from pathlib import Path
import shutil

from geodaten.common.errors import DownloadError
from geodaten.common.io import atomic_path
from geodaten.common.models import DownloadRequest
from geodaten.common.paths import _uses_latest


_active: ContextVar[tuple[Path, Path] | None] = ContextVar("download_checkpoint", default=None)


@contextmanager
def resume_scope(request: DownloadRequest, source: str, workspace: Path):
    # Unversioned live requests must not reuse a prior snapshot of "latest".
    enabled = not request.overwrite and (bool(source) or not _uses_latest(request))
    fingerprint = request.fingerprint
    identity = sha256(f"v1\0{fingerprint}\0{source}".encode()).hexdigest()
    root = workspace.parent / ".resume" / identity
    root.parent.mkdir(parents=True, exist_ok=True)
    with (root.parent / f"{fingerprint}.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise DownloadError("This request is already downloading in the same cache.") from exc
        token = _active.set((workspace.resolve(), root) if enabled else None)
        try:
            yield
            if enabled and root.is_dir():
                shutil.rmtree(root, ignore_errors=True)
        finally:
            _active.reset(token)


def checkpoint_path(path: Path, *, key: str = "", transfer: bool = False) -> Path | None:
    scope = _active.get()
    if scope is None:
        return None
    workspace, root = scope
    path = path.resolve()
    if path.is_relative_to(workspace):
        name = path.relative_to(workspace).as_posix()
    elif transfer:
        name = str(path)
    else:
        return None
    digest = sha256(f"{name}\0{key}".encode()).hexdigest()
    if transfer:
        return root / "transfers" / (digest + ".part")
    return root / "blocks" / (digest + path.suffix)


def restore_checkpoint(path: Path, *, key: str = "", validate=None) -> bool:
    saved = checkpoint_path(path, key=key)
    if saved is None or saved.is_symlink() or not saved.is_file():
        return False
    if validate is not None and not validate(saved):
        saved.unlink(missing_ok=True)
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(saved, path)
    except FileExistsError:
        raise DownloadError(f"Checkpoint target already exists: {path.name}") from None
    except OSError:
        shutil.copyfile(saved, path)
    return True


def restore_raster(path: Path, shape: tuple[int, int, int], *, key: str = "") -> bool:
    import rasterio

    def valid(saved: Path) -> bool:
        try:
            with rasterio.open(saved) as raster:
                return (raster.count, raster.height, raster.width) == shape and raster.crs is not None
        except (OSError, rasterio.errors.RasterioError):
            return False

    return restore_checkpoint(path, key=key, validate=valid)


def save_checkpoint(path: Path, *, key: str = "") -> None:
    saved = checkpoint_path(path, key=key)
    if saved is None:
        return
    with atomic_path(saved) as temporary:
        try:
            os.link(path, temporary)
        except OSError:
            shutil.copyfile(path, temporary)
