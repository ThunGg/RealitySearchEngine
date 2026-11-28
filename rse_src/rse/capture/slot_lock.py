"""Native per-slot ownership. Lock files are stable: never unlink them at runtime."""

from hashlib import sha256
from pathlib import Path

from filelock import FileLock, SoftFileLock


def slot_lock(database, source_id, minute_slot):
    # 64 stable lock files/source cover the 60-minute live window. A very slow
    # holder can delay a later colliding minute, but cannot permit two owners.
    root = Path(str(Path(database).resolve()) + ".slot-locks")
    root.mkdir(parents=True, exist_ok=True)
    name = sha256(source_id.encode("utf-8")).hexdigest()
    lock = FileLock(str(root / f"{name}-{minute_slot % 64}.lock"))
    if isinstance(lock, SoftFileLock):
        raise RuntimeError("Capture requires native OS file locks (macOS/Linux/Windows)")
    return lock
