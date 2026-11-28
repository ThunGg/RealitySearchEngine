"""Ownership, crash recovery and atomic commit regressions; no ML models."""

import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from sqlalchemy.exc import IntegrityError

from rse.capture.control import defer_capture_interrupt
from rse.capture.models import Frame
from rse.capture.repository import SampleRepository
from rse.capture.storage import store_sample
from rse.time_slots import minute_slot


def frame(source="a", age=0):
    stamp = datetime.now(timezone.utc).replace(second=0, microsecond=0) - timedelta(minutes=age)
    return Frame(source, "lta", stamp.isoformat(), b"image")


def detector(fn=None):
    return SimpleNamespace(detect=fn or (lambda f: ({"car": 1}, [], {}, b"thumb")))


@pytest.fixture
def repo(tmp_path):
    result = SampleRepository(tmp_path / "samples.sqlite3")
    result.connect().close()
    return result


def test_live_owner_excludes_threads_but_not_other_slots(repo):
    entered, release = threading.Event(), threading.Event()
    f = frame()

    def slow(value):
        entered.set()
        assert release.wait(5)
        return {}, [], {}, None

    def run():
        with contextlib.closing(repo.connect()) as conn:
            return repo.process(conn, f, detector(slow), 60)

    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(run)
        try:
            assert entered.wait(5)
            with contextlib.closing(repo.connect()) as conn:
                assert not repo.process(
                    conn, f, detector(lambda f: pytest.fail("duplicate inference")), 60
                )
                assert not store_sample(conn, f, {"bypass": 1}, [], None)
                assert repo.process(conn, frame("b"), detector(), 60)
        finally:
            release.set()
        assert job.result(timeout=5)


def test_stale_token_cannot_commit_or_delete_new_owner(repo):
    f = frame()
    with contextlib.closing(repo.connect()) as conn:
        assert repo.claim(conn, f, owner_token="old")
        assert repo.claim(conn, f, owner_token="new", recover=True)
        assert not store_sample(conn, f, {}, [], None, claim_token="old")
        assert store_sample(conn, f, {"new": 1}, [], None, claim_token="new")
        assert conn.execute("SELECT completed,owner_token FROM sample_claims").fetchone() == (
            1,
            "new",
        )


def test_sample_and_completion_rollback_together(repo):
    f = frame()
    with contextlib.closing(repo.connect()) as conn:
        with conn:
            conn.execute(
                "CREATE TRIGGER fail_insert BEFORE INSERT ON samples BEGIN SELECT RAISE(ABORT,'test failure'); END"
            )
        with pytest.raises(IntegrityError):
            repo.process(conn, f, detector(), 60)
        assert conn.execute("SELECT count(*) FROM samples").scalar_one() == 0
        assert conn.execute("SELECT count(*) FROM sample_claims").scalar_one() == 0
        with conn:
            conn.execute("DROP TRIGGER fail_insert")
        assert repo.process(conn, f, detector(), 60)


def test_completed_tombstone_prevents_refill_after_retention(repo):
    old, new = frame(age=1), frame()
    with contextlib.closing(repo.connect()) as conn:
        assert repo.process(conn, old, detector(), 1)
        assert repo.process(conn, new, detector(), 1)
        assert conn.execute("SELECT count(*) FROM samples").scalar_one() == 1
        assert not repo.process(
            conn, old, detector(lambda f: pytest.fail("refilled completed slot")), 1
        )
        assert not store_sample(conn, old, {}, [], None)


def test_expired_during_inference_is_discarded(repo):
    f = frame(age=59)
    future = datetime.now(timezone.utc) + timedelta(minutes=2)

    class Clock:
        @classmethod
        def now(cls, tz):
            return future

    def slow(value):
        clock.start()
        return {}, [], {}, None

    clock = patch("rse.capture.repository.datetime", Clock)
    try:
        with contextlib.closing(repo.connect()) as conn:
            assert not repo.process(conn, f, detector(slow), 60)
            assert conn.execute("SELECT count(*) FROM samples").scalar_one() == 0
            assert conn.execute("SELECT count(*) FROM sample_claims").scalar_one() == 0
    finally:
        clock.stop()


def test_detector_cannot_change_reserved_identity(repo):
    f = frame()

    def mutate(value):
        value.source_id = "wrong"
        value.captured_at = frame(age=1).captured_at
        return {}, [], {}, None

    with contextlib.closing(repo.connect()) as conn:
        assert repo.process(conn, f, detector(mutate), 60)
        assert conn.execute("SELECT source_id,minute_slot FROM samples").fetchone() == (
            "a",
            minute_slot(f.captured_at),
        )


CHILD = """
import contextlib, json, sys, time
from types import SimpleNamespace
from rse.capture.models import Frame
from rse.capture.repository import SampleRepository
repo = SampleRepository(sys.argv[1])
f = Frame(**json.loads(sys.argv[2]))
def detect(f):
    print('claimed', flush=True)
    time.sleep(60)
    return {}, [], {}, None
with contextlib.closing(repo.connect()) as conn:
    repo.process(conn, f, SimpleNamespace(detect=detect), 60)
"""


def test_process_death_releases_native_lock_and_recovers_claim(repo):
    from dataclasses import asdict

    f = frame()
    data = asdict(f)
    data["jpeg"] = ""  # child dies before storage; inference is deliberately blocked
    child = subprocess.Popen(
        [sys.executable, "-c", CHILD, str(repo.path), json.dumps(data)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # Read in a bounded future: failure must not hang the test suite.
        with ThreadPoolExecutor(max_workers=1) as pool:
            ready = pool.submit(child.stdout.readline)
            try:
                assert ready.result(timeout=10).strip() == "claimed"
                with contextlib.closing(repo.connect()) as conn:
                    assert not repo.process(
                        conn, f, detector(lambda f: pytest.fail("live owner stolen")), 60
                    )
            finally:
                child.kill()
                child.wait(timeout=5)
        with contextlib.closing(repo.connect()) as conn:
            assert conn.execute("SELECT completed FROM sample_claims").scalar_one() == 0
            conn.connection.rollback()
            assert repo.process(conn, f, detector(), 60)
            assert conn.execute("SELECT completed FROM sample_claims").scalar_one() == 1
    finally:
        if child.poll() is None:
            child.kill()
        child.communicate(timeout=5)


def test_sigint_finishes_current_commit_and_restores_handler(repo):
    f = frame()
    stop = threading.Event()
    previous = signal.getsignal(signal.SIGINT)

    def interrupt(value):
        os.kill(os.getpid(), signal.SIGINT)
        assert stop.is_set()
        return {}, [], {}, None

    with defer_capture_interrupt(stop), contextlib.closing(repo.connect()) as conn:
        assert repo.process(conn, f, detector(interrupt), 60)
        assert conn.execute("SELECT count(*) FROM samples").scalar_one() == 1
    assert signal.getsignal(signal.SIGINT) == previous


def test_full_sync_and_retention_by_capture_minute(repo):
    with contextlib.closing(repo.connect()) as conn:
        assert conn.execute("PRAGMA synchronous").scalar_one() == 2
        conn.connection.rollback()
        assert repo.process(conn, frame(), detector(), 1)
        assert repo.process(conn, frame(age=1), detector(), 1)
        assert conn.execute("SELECT minute_slot FROM samples").scalar_one() == minute_slot(
            frame().captured_at
        )


def test_process_death_mid_transaction_rolls_back_sample_and_completion(repo):
    from dataclasses import asdict

    f = frame()
    data = asdict(f)
    data["jpeg"] = "image"
    code = """
import json, os, sys
from types import SimpleNamespace
from rse.capture.models import Frame
from rse.capture.repository import SampleRepository
repo = SampleRepository(sys.argv[1])
f = Frame(**json.loads(sys.argv[2]))
f.jpeg = f.jpeg.encode()
conn = repo.connect()
execute = conn.execute
def crash_after_insert(statement, parameters=()):
    result = execute(statement, parameters)
    if not isinstance(statement, str) and getattr(statement, 'is_insert', False):
        os._exit(73)
    return result
conn.execute = crash_after_insert
repo.process(conn, f, SimpleNamespace(detect=lambda f: ({}, [], {}, None)), 60)
"""
    child = subprocess.run(
        [sys.executable, "-c", code, str(repo.path), json.dumps(data)],
        capture_output=True,
        timeout=10,
    )
    assert child.returncode == 73, child.stderr.decode()
    with contextlib.closing(repo.connect()) as conn:
        assert conn.execute("SELECT count(*) FROM samples").scalar_one() == 0
        assert conn.execute("SELECT completed FROM sample_claims").scalar_one() == 0
        conn.connection.rollback()
        assert repo.process(conn, f, detector(), 60)
