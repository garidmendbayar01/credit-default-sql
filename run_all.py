"""Run the whole project: SQL build + exploration -> models -> summary.

Usage (from the project folder):   python run_all.py
In a Jupyter notebook inside notebooks/:   %run ../run_all.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import build_and_explore
import model
import make_summary

if __name__ == "__main__":
    build_and_explore.main()
    out = model.run(model.load_data())
    make_summary.main()
    model.print_report(out)
