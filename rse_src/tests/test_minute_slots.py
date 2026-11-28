import contextlib
import queue
import sqlite3
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rse.capture.models import Frame
from rse.capture.repository import SampleRepository
from rse.capture.sources import LtaCaptureSource
from rse.capture.storage import open_database, store_sample
from rse.capture.transport import enqueue
from rse.db.migrate import upgrade_database
from rse.ranking.repository import CameraReadRepository
from rse.ranking.service import RankingService
from rse.web.schemas import SearchResponse


class MinuteSlotTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = self.root / "samples.db"
        self.now = datetime.now(timezone.utc).replace(second=40, microsecond=0)
        # May be later than wall time; use explicit now in claim tests.
        self.repo = SampleRepository(self.db)

    def frame(self, source="a", age=0, second=5, jpeg=b"first"):
        captured = (self.now - timedelta(minutes=age)).replace(second=second)
        return Frame(source, "lta", captured.isoformat(), jpeg)

    def read(self):
        return CameraReadRepository(self.db, self.root / "locations.db")

    def test_fast_capture_switches_once_per_source_to_normal(self):
        from unittest.mock import Mock

        from rse.capture.application import CaptureApplication

        app = object.__new__(CaptureApplication)
        app.options = SimpleNamespace(fast_capture=True, retention=12)
        app._fast_capture_done = set()
        app.samples = Mock()
        app.samples.fast_fill.return_value = 60
        app.samples.has_full_window.return_value = True
        app.samples.process.return_value = True
        frame = self.frame("a")
        conn, detector = Mock(), Mock()
        self.assertTrue(app.process_frame(conn, frame, detector))
        app.samples.fast_fill.assert_called_once()
        app.samples.process.assert_not_called()
        # Later gaps do not re-enable fast filling for this source.
        app.samples.has_full_window.return_value = False
        self.assertTrue(app.process_frame(conn, frame, detector))
        app.samples.process.assert_called_once()
        self.assertEqual(app.samples.process.call_args.args[3], 12)
        self.assertEqual(app.options.retention, 12)
        app.samples.fast_fill.assert_called_once()
        # Another source retries incomplete initialization, then switches.
        second = self.frame("b")
        app.process_frame(conn, second, detector)
        self.assertNotIn(("b", None), app._fast_capture_done)
        app.samples.has_full_window.return_value = True
        app.process_frame(conn, second, detector)
        self.assertIn(("b", None), app._fast_capture_done)
        fills = app.samples.fast_fill.call_count
        app.process_frame(conn, second, detector)
        self.assertEqual(app.samples.fast_fill.call_count, fills)
        # A failed fill is never marked complete.
        app.samples.fast_fill.side_effect = RuntimeError("failed")
        with self.assertRaises(RuntimeError):
            app.process_frame(conn, self.frame("c"), detector)
        self.assertNotIn(("c", None), app._fast_capture_done)
        # Disabled mode calls the normal path immediately.
        app.options.fast_capture = False
        app.process_frame(conn, self.frame("d"), detector)
        self.assertEqual(app.samples.fast_fill.call_count, fills + 1)

    def test_fast_capture_fills_60_slots_reuses_inference_and_preserves_rows(self):
        from dataclasses import replace
        from unittest.mock import Mock

        from rse.capture.cli import build_parser
        from rse.config import AppConfig
        from rse.time_slots import minute_slot

        config = AppConfig.load(root=self.root)
        config = replace(config, capture=replace(config.capture, fast_capture=False))
        self.assertFalse(build_parser(config).parse_args([]).fast_capture)
        config = replace(config, capture=replace(config.capture, fast_capture=True))
        self.assertTrue(build_parser(config).parse_args([]).fast_capture)
        detector = Mock()
        detector.detect.return_value = ({"car": 3}, [{"label": "car"}], {"rain": "no"}, b"thumb")
        now = datetime.now(timezone.utc)
        current = minute_slot(now)
        frame = Frame("fast", "lta", now.isoformat(), b"repeated")
        old = Frame("fast", "lta", (now - timedelta(minutes=10)).isoformat(), b"original")
        with contextlib.closing(self.repo.connect()) as conn:
            store_sample(conn, old, {"car": 9}, [], None)
            # A completed claim without a sample (e.g. prior retention=1).
            with conn:
                conn.execute(
                    "INSERT INTO sample_claims VALUES (?, ?, ?, ?)",
                    ("fast", current - 20, "old-owner", 1),
                )
            self.assertEqual(self.repo.fast_fill(conn, frame, detector), 59)
            detector.detect.assert_called_once()
            rows = conn.execute(
                "SELECT minute_slot,captured_at,image_jpeg,thumbnail_jpeg FROM samples WHERE source_id='fast'"
            ).fetchall()
            self.assertEqual({r[0] for r in rows}, set(range(current - 59, current + 1)))
            for slot, captured, jpeg, thumb in rows:
                self.assertEqual(minute_slot(captured), slot)
                if slot == current - 10:
                    self.assertEqual(jpeg, b"original")
                    self.assertEqual(captured, old.captured_at)
                else:
                    self.assertEqual(datetime.fromisoformat(captured).timestamp(), slot * 60)
                    self.assertEqual((jpeg, thumb), (b"repeated", b"thumb"))
            self.assertEqual(self.repo.fast_fill(conn, frame, detector), 0)
            detector.detect.assert_called_once()
            self.assertEqual(
                self.repo.fast_fill(
                    conn, replace(frame, source_id="other", source_type="youtube"), detector
                ),
                60,
            )
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0], 120)
            detector.detect.side_effect = RuntimeError("inference failed")
            with self.assertRaises(RuntimeError):
                self.repo.fast_fill(conn, replace(frame, source_id="failed"), detector)
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM samples WHERE source_id='failed'").fetchone()[0],
                0,
            )
            self.assertEqual(
                self.repo.fast_fill(
                    conn, replace(frame, source_id="removed"), detector, lambda: False
                ),
                0,
            )

    def test_fast_capture_respects_active_slot_lock_and_retries(self):
        from unittest.mock import Mock

        from rse.capture.slot_lock import slot_lock
        from rse.time_slots import minute_slot

        now = datetime.now(timezone.utc)
        frame = Frame("locked", "lta", now.isoformat(), b"jpeg")
        detector = Mock()
        detector.detect.return_value = ({}, [], {}, None)
        with contextlib.closing(self.repo.connect()) as conn:
            with slot_lock(self.db, frame.source_id, minute_slot(now) - 10):
                self.assertEqual(self.repo.fast_fill(conn, frame, detector), 59)
            self.assertEqual(self.repo.fast_fill(conn, frame, detector), 1)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0], 60)

    def test_first_wins_per_source_and_timezone_across_restart(self):
        with contextlib.closing(self.repo.connect()) as conn:
            first = self.frame()
            self.assertTrue(self.repo.claim(conn, first, now=self.now, owner_token="first"))
            store_sample(conn, first, {"car": 1}, [], None, claim_token="first")
        with contextlib.closing(SampleRepository(self.db).connect()) as conn:
            duplicate = self.frame(second=20, jpeg=b"second")
            self.assertFalse(self.repo.claim(conn, duplicate, now=self.now))
            store_sample(conn, duplicate, {"car": 99}, [], None)
            self.assertTrue(self.repo.claim(conn, self.frame("b"), now=self.now))
            offset = Frame(
                "a",
                "lta",
                self.now.replace(second=10).astimezone(timezone(timedelta(hours=8))).isoformat(),
                b"x",
            )
            self.assertFalse(self.repo.claim(conn, offset, now=self.now))
            row = conn.execute("SELECT detected_objects,image_jpeg FROM samples").fetchone()
            self.assertEqual(row, ('{"car": 1}', b"first"))

    def test_concurrent_claims_only_one_winner(self):
        self.repo.connect().close()
        barrier = threading.Barrier(2)

        def claim(_):
            with contextlib.closing(self.repo.connect()) as conn:
                barrier.wait()
                return self.repo.claim(conn, self.frame(), now=self.now)

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sorted(pool.map(claim, range(2))), [False, True])

    def test_duplicate_never_calls_detector_and_failure_reopens_slot(self):
        detector = SimpleNamespace(detect=lambda f: ({"car": 1}, [], {}, None))
        frame = Frame(
            "a",
            "lta",
            datetime.now(timezone.utc).replace(second=0, microsecond=0).isoformat(),
            b"first",
        )
        with (
            contextlib.closing(self.repo.connect()) as conn,
            patch.object(detector, "detect", wraps=detector.detect) as detect,
        ):
            self.assertTrue(self.repo.process(conn, frame, detector, 60))
            self.assertFalse(self.repo.process(conn, frame, detector, 60))
            self.assertEqual(detect.call_count, 1)
            failed = Frame("failed", "lta", frame.captured_at, b"x")
            detect.side_effect = RuntimeError("model error")
            with self.assertRaises(RuntimeError):
                self.repo.process(conn, failed, detector, 60)
            detect.side_effect = None
            next_frame = Frame("failed", "lta", frame.captured_at, b"replacement")
            self.assertTrue(self.repo.process(conn, next_frame, detector, 60))
            self.assertFalse(self.repo.process(conn, next_frame, detector, 60))
            self.assertEqual(detect.call_count, 3)
            self.assertEqual(
                conn.execute("SELECT image_jpeg FROM samples WHERE source_id='failed'").fetchone()[
                    0
                ],
                b"replacement",
            )

    def test_write_failure_and_inactive_source_reopen_slot(self):
        detector = SimpleNamespace(detect=lambda f: ({"car": 1}, [], {}, None))
        frame = Frame(
            "write",
            "lta",
            datetime.now(timezone.utc).replace(second=0, microsecond=0).isoformat(),
            b"retry",
        )
        with contextlib.closing(self.repo.connect()) as conn:
            with patch.object(self.repo, "store", side_effect=RuntimeError("write failure")):
                with self.assertRaises(RuntimeError):
                    self.repo.process(conn, frame, detector, 60)
            self.assertFalse(
                self.repo.process(conn, frame, detector, 60, still_active=lambda: False)
            )
            self.assertTrue(self.repo.process(conn, frame, detector, 60))
            self.assertFalse(self.repo.process(conn, frame, detector, 60))

    def test_error_after_commit_does_not_release_successful_slot(self):
        detector = SimpleNamespace(detect=lambda f: ({"car": 1}, [], {}, None))
        frame = Frame(
            "committed",
            "lta",
            datetime.now(timezone.utc).replace(second=0, microsecond=0).isoformat(),
            b"saved",
        )
        store = self.repo.store

        def commit_then_fail(*args, **kwargs):
            store(*args, **kwargs)
            raise RuntimeError("after commit")

        with contextlib.closing(self.repo.connect()) as conn:
            with patch.object(self.repo, "store", side_effect=commit_then_fail):
                with self.assertRaises(RuntimeError):
                    self.repo.process(conn, frame, detector, 60)
            self.assertFalse(self.repo.process(conn, frame, detector, 60))

    def test_sparse_sources_and_all_three_model_ranges(self):
        with contextlib.closing(open_database(self.db)) as conn:
            for age in range(0, 60, 5):
                store_sample(conn, self.frame("sparse", age), {"car": 8}, [], None)
            for age in range(60):
                store_sample(conn, self.frame("dense", age), {"car": 8}, [], None)
        for start, end, sparse_count in [(0, 29, 6), (30, 59, 6), (0, 59, 12)]:
            service = RankingService(
                self.read(),
                lambda q: {"start": start, "end": end},
                lambda q, objects: {"similarity_score": 0.8, "DNew": {"car": 8}},
            )
            result = service.rank("query", reference_time=self.now)
            SearchResponse.model_validate(result)
            sources = {s["source_id"]: s for s in result["sources"]}
            self.assertEqual(sources["sparse"]["sample_count"], sparse_count)
            self.assertAlmostEqual(sources["sparse"]["mean_score"], 0.8)
            self.assertAlmostEqual(sources["dense"]["mean_score"], 0.8)
            self.assertEqual(
                len(sources["sparse"]["missing_slots"]), end - start + 1 - sparse_count
            )
            self.assertAlmostEqual(sources["sparse"]["slot_coverage"], 0.2)
        self.assertEqual(
            [
                r
                for r in self.read().samples_in_scope(1, 4, reference_time=self.now)
                if r["source_id"] == "sparse"
            ],
            [],
        )

    def test_slot_boundaries_future_and_expiration(self):
        with contextlib.closing(self.repo.connect()) as conn:
            for age in [0, 29, 30, 59, 60]:
                frame = self.frame(str(age), age)
                self.assertEqual(
                    self.repo.claim(conn, frame, now=self.now, owner_token=str(age)), age < 60
                )
                if age < 60:
                    store_sample(conn, frame, {}, [], None, claim_token=str(age))
            self.assertFalse(self.repo.claim(conn, self.frame("future", -1), now=self.now))
        for bounds, expected in [((0, 29), {"0", "29"}), ((30, 59), {"30", "59"})]:
            self.assertEqual(
                {
                    r["source_id"]
                    for r in self.read().samples_in_scope(*bounds, reference_time=self.now)
                },
                expected,
            )
        self.assertNotIn(
            "59",
            {
                r["source_id"]
                for r in self.read().samples_in_scope(
                    0, 59, reference_time=self.now + timedelta(minutes=1)
                )
            },
        )

    def test_legacy_duplicates_archived_first_id_retained(self):
        with sqlite3.connect(self.db) as conn:
            conn.execute(
                "CREATE TABLE samples(id INTEGER PRIMARY KEY,source_id TEXT,source_type TEXT,captured_at TEXT,detected_objects TEXT,detections TEXT)"
            )
            for i, stamp in [
                (1, self.frame(second=20).captured_at),
                (2, self.frame(second=5).captured_at),
                (3, "bad"),
            ]:
                conn.execute(
                    "INSERT INTO samples VALUES(?,?,?,?,?,?)", (i, "a", "lta", stamp, "{}", "[]")
                )
        upgrade_database(self.db, "samples")
        with sqlite3.connect(self.db) as conn:
            self.assertEqual(conn.execute("SELECT id FROM samples").fetchall(), [(1,)])
            self.assertEqual(
                conn.execute("SELECT id FROM samples_pre_slots_archive ORDER BY id").fetchall(),
                [(2,), (3,)],
            )
            self.assertEqual(conn.execute("SELECT count(*) FROM sample_claims").fetchone()[0], 1)

    def test_queue_preserves_first_accepted_frame(self):
        frames = queue.Queue(maxsize=1)
        first, second = self.frame(), self.frame(second=20)
        self.assertTrue(enqueue(frames, first))
        self.assertFalse(enqueue(frames, second))
        self.assertIs(frames.get(), first)

    def test_lta_preserves_provider_timestamp(self):
        stamp = (datetime.now(timezone.utc) - timedelta(minutes=4)).isoformat()
        stop = threading.Event()

        class Controller:
            @contextlib.contextmanager
            def unit(self, stop):
                yield True

            def call(self, fn, *args):
                return fn(*args)

        source = LtaCaptureSource(Controller())
        source.http = SimpleNamespace(
            fetch_cameras=lambda: [{"camera_id": "1", "timestamp": stamp, "image": "url"}],
            download_image=lambda u: b"jpeg",
            close=lambda: None,
        )
        frames, locations = queue.Queue(), queue.Queue()
        real_enqueue = enqueue

        def accept(q, frame):
            result = real_enqueue(q, frame)
            if frame.jpeg:
                stop.set()
            return result

        with (
            patch("rse.capture.sources.enqueue", side_effect=accept),
            patch("rse.capture.sources.reconcile_initial_lta_sources", return_value=None),
            patch("rse.capture.sources.camera_descriptions", return_value={}),
        ):
            worker = threading.Thread(
                target=source.run,
                args=(
                    frames,
                    locations,
                    stop,
                    1,
                    240,
                    {"snapshot": {"lta_ids": {"lta:1"}}},
                    "unused",
                ),
            )
            worker.start()
            worker.join(timeout=5)
            stop.set()
            worker.join(timeout=2)
            self.assertFalse(worker.is_alive())
        self.assertEqual(frames.get_nowait().captured_at, stamp)
