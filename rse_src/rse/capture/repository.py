from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from rse.time_slots import capture_time, minute_slot

from . import storage


class SampleRepository:
    def __init__(self, path: Path):
        self.path = path

    def connect(self):
        return storage.open_database(self.path)

    def claim(self, connection, frame, *, now=None, owner_token=None, recover=False):
        """Short atomic reservation; recover=True requires holding slot_lock.

        Low-level claim callers must hold the same native lock until completion.
        Application callers should use process(), which owns the full lifecycle.
        """
        from uuid import uuid4

        now = now or datetime.now(timezone.utc)
        captured = capture_time(frame.captured_at)
        slot, current = minute_slot(captured), minute_slot(now)
        if captured > now or not 0 <= current - slot <= 59:
            return False
        token = owner_token or uuid4().hex
        with connection:
            connection.execute("DELETE FROM sample_claims WHERE minute_slot < ?", (current - 59,))
            connection.execute("DELETE FROM samples WHERE minute_slot < ?", (current - 59,))
            if recover:
                # Acquiring the native lock confirms that the previous owner has released it.
                connection.execute(
                    "DELETE FROM sample_claims WHERE source_id=? AND minute_slot=? "
                    "AND completed=0 AND NOT EXISTS "
                    "(SELECT 1 FROM samples WHERE source_id=? AND minute_slot=?)",
                    (frame.source_id, slot, frame.source_id, slot),
                )
            result = connection.execute(
                "INSERT OR IGNORE INTO sample_claims "
                "(source_id,minute_slot,owner_token,completed) "
                "SELECT ?,?,?,0 WHERE NOT EXISTS "
                "(SELECT 1 FROM samples WHERE source_id=? AND minute_slot=?)",
                (frame.source_id, slot, token, frame.source_id, slot),
            )
            return result.rowcount == 1

    def process(
        self,
        connection,
        frame,
        detector,
        retention,
        still_active=lambda: True,
        *,
        refill_missing=False,
    ):
        from dataclasses import replace
        from uuid import uuid4

        from filelock import Timeout

        from .slot_lock import slot_lock

        # Pin identity and input bytes, so a caller/detector cannot move the
        # result to another source/minute while the resource is locked.
        frame = replace(frame)
        slot = minute_slot(frame.captured_at)
        token = uuid4().hex
        lock = slot_lock(self.path, frame.source_id, slot)
        try:
            lock.acquire(timeout=0)
        except Timeout:
            return False
        try:
            # Start the try/finally before claim: even an interrupt immediately
            # after its COMMIT must run token-scoped cleanup.
            try:
                if refill_missing:
                    # Fast mode may restore rows removed by a smaller retention.
                    # Holding the native lock makes tombstone recovery safe.
                    with connection:
                        connection.execute(
                            "DELETE FROM sample_claims WHERE source_id=? AND minute_slot=? "
                            "AND completed=1 AND NOT EXISTS "
                            "(SELECT 1 FROM samples WHERE source_id=? AND minute_slot=?)",
                            (frame.source_id, slot, frame.source_id, slot),
                        )
                if not self.claim(connection, frame, owner_token=token, recover=True):
                    return False
                counts, boxes, weather, thumbnail = detector.detect(replace(frame))
                now = datetime.now(timezone.utc)
                if (
                    not still_active()
                    or capture_time(frame.captured_at) > now
                    or not 0 <= minute_slot(now) - slot <= 59
                ):
                    return False
                return self.store(
                    connection,
                    frame,
                    counts,
                    boxes,
                    thumbnail,
                    retention,
                    weather,
                    claim_token=token,
                )
            finally:
                with connection:
                    connection.execute(
                        "DELETE FROM sample_claims WHERE source_id=? AND minute_slot=? "
                        "AND owner_token=? AND completed=0 AND NOT EXISTS "
                        "(SELECT 1 FROM samples WHERE source_id=? AND minute_slot=?)",
                        (frame.source_id, slot, token, frame.source_id, slot),
                    )
        finally:
            lock.release()

    def has_full_window(self, connection, source_id):
        current = minute_slot(datetime.now(timezone.utc))
        return (
            connection.execute(
                "SELECT COUNT(*) FROM samples WHERE source_id=? AND minute_slot BETWEEN ? AND ?",
                (source_id, current - 59, current),
            ).fetchone()[0]
            == 60
        )

    def fast_fill(self, connection, frame, detector, still_active=lambda: True):
        """Fill missing slots with one inference result; timestamps are synthetic.

        Existing samples and live reservations remain authoritative. All writes
        use the normal per-slot lock/claim lifecycle, including crash recovery.
        """
        from dataclasses import replace

        if not still_active():
            return 0
        frame = replace(frame)
        current = minute_slot(datetime.now(timezone.utc))
        existing = {
            row[0]
            for row in connection.execute(
                "SELECT minute_slot FROM samples WHERE source_id=? AND minute_slot BETWEEN ? AND ?",
                (frame.source_id, current - 59, current),
            )
        }
        if len(existing) == 60:
            return 0
        result = detector.detect(replace(frame))
        if not still_active():
            return 0

        class CachedDetector:
            def detect(self, _frame):
                return result

        # Inference may be slow: anchor the window AFTER it completes.
        current = minute_slot(datetime.now(timezone.utc))
        cached = CachedDetector()
        filled = 0
        for slot in range(current - 59, current + 1):
            if not still_active():
                break
            timestamp = datetime.fromtimestamp(slot * 60, timezone.utc).isoformat(
                timespec="milliseconds"
            )
            synthetic = replace(frame, captured_at=timestamp)
            filled += self.process(
                connection, synthetic, cached, 60, still_active, refill_missing=True
            )
        return filled

    def store(
        self, connection, frame, counts, boxes, thumbnail, retention, weather, *, claim_token=None
    ):
        return storage.store_sample(
            connection, frame, counts, boxes, thumbnail, retention, weather, claim_token=claim_token
        )


class SourceRegistry:
    def __init__(self, path: Path, key_file: Path):
        self.path, self.key_file = path, key_file

    def seed(self, urls, lta_limit, places):
        storage.seed_source_registry(self.path, self.key_file, urls, lta_limit, places)

    def snapshot(self):
        return storage.load_capture_sources(self.path, self.key_file)
