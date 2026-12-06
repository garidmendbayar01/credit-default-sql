"""Shared paths and small helpers."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DB_PATH = DATA_DIR / "lending.duckdb"
SQL_DIR = ROOT / "sql"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

# Chart colors (validated categorical palette, light mode)
BLUE, ORANGE, AQUA, GRAY, TEXT, TEXT2 = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919", "#666666"


def connect():
    import duckdb
    DATA_DIR.mkdir(exist_ok=True)
    return duckdb.connect(str(DB_PATH))


def read_named_queries(path):
    """Split a .sql file into {name: sql} using '-- name: <name>' markers."""
    text = Path(path).read_text()
    parts = re.split(r"^--\s*name:\s*(\S+)\s*$", text, flags=re.MULTILINE)
    # parts = [preamble, name1, body1, name2, body2, ...]
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


def style_axes(ax):
    """Recessive axes: no top/right spines, light grid."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.title.set_color(TEXT)
    ax.xaxis.label.set_color(TEXT2)
    ax.yaxis.label.set_color(TEXT2)
