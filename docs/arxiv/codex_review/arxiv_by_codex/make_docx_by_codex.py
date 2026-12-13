"""Compatibility entry point: build Word from the canonical manuscript."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parents[2] / "make_docx.py"),
                   run_name="__main__")
