from __future__ import annotations

import logging
import os
import select
import struct
import sys
import threading
from contextlib import contextmanager

LOG = logging.getLogger("rse.capture")
PAUSE_KEY = b"\x10"


class PauseController:
    """Admission gate: finish active units, then block new units until resume."""

    def __init__(self):
        self.condition = threading.Condition()
        self.paused = False
        self.active = 0
        self.closed = False
        self.children = set()
        self.pending = {}
        self.reported = False

    def _send(self, process, command):
        try:
            process.stdin.write(command)
            process.stdin.flush()
        except (OSError, ValueError, BrokenPipeError):
            pass

    def register_child(self, process):
        with self.condition:
            self.children.add(process)
            if self.paused:
                self.pending[process] = self.pending.get(process, 0) + 1
                self._send(process, b"P")

    def unregister_child(self, process):
        with self.condition:
            self.children.discard(process)
            self.pending.pop(process, None)
            self._report_paused()
            self.condition.notify_all()

    def acknowledged(self, process):
        with self.condition:
            count = self.pending.get(process, 0)
            if count <= 1:
                self.pending.pop(process, None)
            else:
                self.pending[process] = count - 1
            self._report_paused()

    def _report_paused(self):
        if (
            self.paused
            and not self.active
            and not self.pending
            and not self.closed
            and not self.reported
        ):
            self.reported = True
            LOG.warning("[PAUSED] Da tam dung tat ca cong viec. Ctrl+P de tiep tuc.")

    def toggle(self):
        with self.condition:
            if self.closed:
                return
            self.paused = not self.paused
            self.reported = False
            for process in list(self.children):
                if self.paused:
                    self.pending[process] = self.pending.get(process, 0) + 1
                self._send(process, b"P" if self.paused else b"R")
            if self.paused:
                LOG.warning(
                    "[PAUSE REQUESTED] Dang cho cac luot hien tai hoan tat (%d); Ctrl+P de tiep tuc.",
                    self.active,
                )
                self._report_paused()
            else:
                LOG.warning("[RESUMED] Da tiep tuc tat ca luong.")
            self.condition.notify_all()

    @contextmanager
    def unit(self, stop=None, child=None):
        with self.condition:
            while (
                self.paused
                and not self.pending.get(child, 0)
                and not self.closed
                and not (stop and stop.is_set())
            ):
                self.condition.wait(0.2)
            admitted = not self.closed and not (stop and stop.is_set())
            if admitted:
                self.active += 1
        try:
            yield admitted
        finally:
            if admitted:
                with self.condition:
                    self.active -= 1
                    self._report_paused()

    def call(self, function, *args):
        with self.unit() as admitted:
            if admitted:
                return function(*args)

    def close(self):
        with self.condition:
            self.closed = True
            self.paused = False
            for process in list(self.children):
                self._send(process, b"R")
            self.condition.notify_all()


class ConsolePauseKey:
    """Read Ctrl+P without Enter; restore terminal settings on every exit."""

    def __init__(self, controller):
        self.controller = controller
        self.done = threading.Event()
        self.thread = None
        self.settings = None

    def start(self):
        if os.name != "posix" or not sys.stdin.isatty():
            LOG.warning(
                "Ctrl+P unavailable: run in VS Code Integrated Terminal (not Debug Console/Output)."
            )
            return
        import termios

        try:
            self.fd = sys.stdin.fileno()
            self.settings = termios.tcgetattr(self.fd)
            settings = termios.tcgetattr(self.fd)
            settings[3] &= ~(termios.ICANON | termios.ECHO)
            settings[6][termios.VMIN] = 0
            settings[6][termios.VTIME] = 0
            termios.tcsetattr(self.fd, termios.TCSANOW, settings)
            self.thread = threading.Thread(target=self.listen, daemon=True, name="pause-key")
            self.thread.start()
            LOG.info("Ctrl+P: pause/resume all work; Ctrl+C: exit. Focus this terminal first.")
        except (OSError, ValueError, termios.error):
            self.close()
            LOG.exception("Could not enable console pause key")

    def listen(self):
        try:
            while not self.done.is_set():
                if select.select([self.fd], [], [], 0.2)[0]:
                    data = os.read(self.fd, 64)
                    if not data:
                        return
                    for key in data:
                        if key == PAUSE_KEY[0]:
                            self.controller.toggle()
        except (OSError, ValueError):
            if not self.done.is_set():
                LOG.exception("Console pause key stopped")

    def close(self):
        self.done.set()
        if self.thread:
            self.thread.join(timeout=0.5)
        if self.settings is not None:
            import termios

            termios.tcsetattr(self.fd, termios.TCSANOW, self.settings)
            self.settings = None


def youtube_child_checkpoint():
    """Parent requests P; acknowledge at the next complete frame boundary."""
    if not select.select([sys.stdin.buffer], [], [], 0)[0]:
        return
    command = os.read(sys.stdin.fileno(), 1)
    if not command:
        raise InterruptedError("Parent closed capture control pipe")
    if command == b"P":
        sys.stdout.buffer.write(struct.pack("!I", 0))
        sys.stdout.buffer.flush()
        while True:
            command = os.read(sys.stdin.fileno(), 1)
            if command == b"R":
                return
            if not command:
                raise InterruptedError("Parent closed capture control pipe")


@contextmanager
def defer_capture_interrupt(stop):
    """SIGINT closes admission; the current inference/commit finishes normally."""
    import signal

    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.getsignal(signal.SIGINT)

    def request_stop(signum, frame):
        stop.set()

    signal.signal(signal.SIGINT, request_stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
