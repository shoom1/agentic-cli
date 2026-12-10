"""One process at a time in a stored conversation.

Two CLIs on one conversation lose a turn: Deep Agents keeps only one of two
runs that start from the same checkpoint, and ADK fails the second writer's
turn. So the CLI holds a lock on the conversation it has open, and refuses
one another process holds (``BaseCLIApp``: ``--resume <id>``, ``/resume``,
``--continue``).

A lock is an ``flock`` on a private file under ``<sessions_dir>/locks/``,
named by a hash of the conversation's key (the backend, the store, the app,
the user and the id: the same id in another backend is another
conversation). The OS releases it when the process ends, however it ends,
so a crash leaves nothing held. The holder writes its process id into the
file, for the refusal to name. ``flock`` is POSIX; where it is unavailable
nothing is locked, as before. It guards one machine: a shared Postgres store
is not covered.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - not POSIX
    fcntl = None  # type: ignore[assignment]

#: What a holder's process id reads as when its file holds none.
UNKNOWN_HOLDER = 0


class ConversationLock:
    """The lock on the one conversation this process has open.

    A conversation left while its background sub-agents still work is
    ``keep``-ed: it stays held, beside the open one, until ``let_go`` (its
    last background run ended) or ``close`` (the process exits), so no other
    process opens it meanwhile.

    Args:
        folder: Where the lock files live.
    """

    def __init__(self, folder: Path) -> None:
        self._folder = folder
        self._key: tuple | None = None
        self._fd: int | None = None
        # Conversations left but still held, by key: the open file of each.
        self._kept: dict[tuple, int] = {}

    def take(self, key: tuple) -> int | None:
        """Hold ``key``'s conversation, letting go of the one held before.

        Returns:
            None once it is held (already, or now); the process id of
            another process that holds it (``UNKNOWN_HOLDER`` when it wrote
            none), and the conversation held before stays held.
        """
        taken = self.acquire(key)
        if isinstance(taken, int):
            return taken
        self.commit(taken)
        return None

    def acquire(self, key: tuple) -> "Taken | int":
        """Hold ``key``'s conversation as well as the one held now.

        A switch that may still fail holds both: ``commit`` lets the one
        before go once it is done, ``abandon`` lets the new one go else.

        Returns:
            The new hold, or the process id of another process that holds it.
        """
        if fcntl is None or key == self._key:
            return Taken(key, None)
        kept = self._kept.pop(key, None)
        if kept is not None:
            # A second lock of this process on its own file would be refused,
            # as another process's: the hold it kept is taken back.
            return Taken(key, kept, kept=True)
        self._folder.mkdir(parents=True, exist_ok=True)
        fd = os.open(self._path(key), os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            holder = _holder(fd)
            os.close(fd)
            return holder
        os.ftruncate(fd, 0)
        os.write(fd, str(os.getpid()).encode())
        return Taken(key, fd)

    def commit(self, taken: "Taken") -> None:
        """Keep ``taken`` alone: the one held before is let go."""
        if taken.fd is None:  # held already, or nothing locks here
            return
        self.release()
        self._key, self._fd = taken.key, taken.fd

    def abandon(self, taken: "Taken", *, keep: bool = True) -> None:
        """Let ``taken`` go: the switch did not happen (one taken back from
        ``keep`` is kept again, unless ``keep`` is False: nothing keeps it
        any more, its background runs having ended meanwhile)."""
        if taken.fd is None:
            return
        if taken.kept and keep:
            self._kept[taken.key] = taken.fd
        else:
            os.close(taken.fd)

    def keep(self) -> tuple | None:
        """Keep the conversation held now held through the next switch.

        Called before a switch commits: ``commit`` then lets go of nothing,
        and the conversation stays held until ``let_go`` or ``close``.

        Returns:
            Its key; None when nothing is held.
        """
        if self._key is None or self._fd is None:
            return None
        key = self._key
        self._kept[key] = self._fd
        self._key = self._fd = None
        return key

    @property
    def kept(self) -> frozenset[tuple]:
        """The keys of the conversations kept held (``keep``)."""
        return frozenset(self._kept)

    def let_go(self, key: tuple) -> bool:
        """Let go of the kept conversation ``key``.

        Returns:
            Whether it was kept.
        """
        fd = self._kept.pop(key, None)
        if fd is None:
            return False
        os.close(fd)
        return True

    def close(self) -> None:
        """Let go of every conversation held, the open one and the kept ones (at exit)."""
        self.release()
        for key in list(self._kept):
            self.let_go(key)

    def release(self) -> None:
        """Let go of the conversation held (closing the file releases the lock)."""
        if self._fd is not None:
            os.close(self._fd)
        self._key = self._fd = None

    def _path(self, key: tuple) -> Path:
        digest = hashlib.sha256(json.dumps(list(key)).encode()).hexdigest()[:32]
        return self._folder / f"{digest}.lock"


@dataclass(frozen=True, slots=True)
class Taken:
    """A conversation held before the switch to it is done (``acquire``)."""

    key: tuple
    fd: int | None
    #: Taken back from ``ConversationLock.keep``, not locked anew.
    kept: bool = False


def _holder(fd: int) -> int:
    try:
        return int(os.pread(fd, 32, 0).decode().strip() or UNKNOWN_HOLDER)
    except (OSError, ValueError):
        return UNKNOWN_HOLDER
