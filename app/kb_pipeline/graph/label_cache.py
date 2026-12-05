"""Label extraction replies, kept per label version (B2).

Console and scheduled label extractions use schema_flow.suggest_schema_version. Build cleanup only knows
which responses were used by that build. Storing label responses separately lets later extractions reuse them.

They now live in their own file next to the build cache (cache/<kb>.labels.sqlite), which the build's clean-up
never opens. Who owns a reply, and when it goes:
- a successful extraction: the version it made owns every reply it read or wrote. Two versions can own the same
  reply (an identical question); it stays while either is in the version ring;
- a failed or cancelled extraction makes no version, so its replies have no owner. Only replies that passed their
  format check are cached at all (ChatClient), so they are reusable: a retry with the same sample gets them back.
  They stay until the next successful extraction, which reclaims every reply no version in the ring owns;
- a version leaving the ring (the ring is full, an upload pushed it out) loses its ownership at that next
  reclamation;
- deleting the knowledge graph (or the knowledge base) deletes the file: the versions are cleared too.
The raw replies of a failed step are not kept (they failed their check, and for a personal library they are
document text); the step and the error class are in the task or build record instead.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from .llm import LLMCache

SUFFIX = ".labels.sqlite"


def label_cache_path(settings: Any, collection: str) -> Path:
    from ..vector.qdrant import graph_collection_short_name

    return Path(settings.graph_work_dir) / "cache" / f"{graph_collection_short_name(collection)}{SUFFIX}"


class LabelCache(LLMCache):
    """A response cache that notes the keys an extraction read or wrote, so the version made from them can own
    them."""

    def __init__(self, path: Path | str | None) -> None:
        super().__init__(path)
        self.touched: set[str] = set()
        if self._con is not None:
            self._con.execute("CREATE TABLE IF NOT EXISTS owners (key TEXT NOT NULL, version_id TEXT NOT NULL, "
                              "PRIMARY KEY (key, version_id))")
            self._con.commit()

    def get(self, key: str) -> str | None:
        hit = super().get(key)
        if hit is not None:
            self.touched.add(key)
        return hit

    def put(self, key: str, model: str, response: str) -> None:
        super().put(key, model, response)
        self.touched.add(key)

    def own(self, version_id: str) -> int:
        """The version just made owns the replies this extraction used."""
        if self._con is None or not self.touched:
            return 0
        with self._lock:
            self._con.executemany("INSERT OR IGNORE INTO owners(key, version_id) VALUES (?, ?)",
                                  [(k, str(version_id)) for k in sorted(self.touched)])
            self._con.commit()
        return len(self.touched)

    def reclaim(self, ring: Iterable[str]) -> int:
        """Drop the ownership of versions no longer in the ring, then every reply nobody owns. Returns the number
        of replies deleted."""
        if self._con is None:
            return 0
        keep = sorted({str(v) for v in ring})
        with self._lock:
            marks = ",".join("?" for _ in keep)
            self._con.execute(f"DELETE FROM owners WHERE version_id NOT IN ({marks})" if keep else "DELETE FROM owners", keep)
            cur = self._con.execute("DELETE FROM responses WHERE key NOT IN (SELECT key FROM owners)")
            removed = int(cur.rowcount or 0)
            self._con.commit()
        return removed

    def owners(self) -> dict[str, set[str]]:
        if self._con is None:
            return {}
        out: dict[str, set[str]] = {}
        with self._lock:
            for key, version in self._con.execute("SELECT key, version_id FROM owners"):
                out.setdefault(str(version), set()).add(str(key))
        return out


def remove_label_cache(settings: Any, collection: str) -> list[str]:
    """Delete the file with its journal (graph deletion); returns what was removed."""
    removed = []
    base = label_cache_path(settings, collection)
    for suffix in ("", "-wal", "-shm"):
        path = Path(str(base) + suffix)
        if path.exists():
            path.unlink(missing_ok=True)
            if not suffix:
                removed.append(str(path))
    return removed
