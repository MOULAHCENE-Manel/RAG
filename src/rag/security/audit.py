"""Journal d'audit chaîné (chaque entrée contient le hash de la précédente).

Toute modification ou suppression a posteriori d'une entrée casse la chaîne et est détectée
par `verify()`. Permet de reconstituer qui a vu quoi, quand (exigence de traçabilité).
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

from ..storage import Store


def _hash(prev_hash: str, entry: dict[str, Any]) -> str:
    payload = json.dumps(entry, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256((prev_hash + payload).encode()).hexdigest()


class AuditLog:
    def __init__(self, store: Store) -> None:
        self.store = store

    def log(self, actor: str, action: str, resource: str | None = None, **details: Any) -> None:
        with self.store.lock:
            entry = {"ts": round(time.time(), 6), "actor": actor, "action": action,
                     "resource": resource, "details": details}
            prev = self.store.last_audit_hash()
            self.store.insert_audit(entry, prev, _hash(prev, entry))

    def verify(self) -> dict[str, Any]:
        prev = "0" * 64
        rows = self.store.iter_audit()
        for row in rows:
            entry = {"ts": row["ts"], "actor": row["actor"], "action": row["action"],
                     "resource": row["resource"], "details": row["details"]}
            if row["prev_hash"] != prev or _hash(prev, entry) != row["hash"]:
                return {"valid": False, "entries": len(rows), "broken_at": row["id"]}
            prev = row["hash"]
        return {"valid": True, "entries": len(rows), "broken_at": None}

    def tail(self, limit: int = 100) -> list[dict[str, Any]]:
        return self.store.iter_audit(limit=limit)
