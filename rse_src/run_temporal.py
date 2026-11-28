import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rse.runtime import prepare_runtime

prepare_runtime()
from rse.temporal.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
