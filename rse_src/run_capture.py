import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_grab":
        from rse.capture.youtube_child import main as child_main

        return child_main(sys.argv[2:])
    from rse.capture.cli import main as capture_main

    return capture_main()


if __name__ == "__main__":
    raise SystemExit(main())
