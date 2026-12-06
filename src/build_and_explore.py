"""Step 0-2: load the raw CSV into DuckDB, build the modeling table with SQL,
run the exploration queries, and save their results and two charts."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (connect, read_named_queries, RAW_DIR, SQL_DIR, RESULTS_DIR,
                    FIG_DIR, BLUE, TEXT2, style_axes)


def ensure_raw_loaded(con):
    tables = {r[0] for r in con.sql("SELECT table_name FROM information_schema.tables").fetchall()}
    if "loans_raw" in tables:
        print("loans_raw already loaded - skipping CSV import.")
        return
    files = sorted(RAW_DIR.glob("*accepted*.csv*"))
    if not files:
        raise FileNotFoundError(f"Put accepted_2007_to_2018Q4.csv(.gz) in {RAW_DIR}")
    print(f"Loading {files[0].name} into DuckDB (takes 1-3 minutes)...")
    con.execute(f"CREATE TABLE loans_raw AS SELECT * FROM read_csv('{files[0].as_posix()}', sample_size = -1)")


def bar_chart(df, xcol, title, path):
    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=150)
    bars = ax.bar(df[xcol].astype(str), df["default_rate"] * 100, color=BLUE, width=0.6)
    for b, v in zip(bars, df["default_rate"] * 100):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}%", ha="center", fontsize=8, color=TEXT2)
    ax.set_ylabel("Default rate (%)")
    ax.set_title(title, fontsize=11, loc="left")
    style_axes(ax)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    out = RESULTS_DIR / "exploration"
    out.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)

    con = connect()
    ensure_raw_loaded(con)

    print("Building loans_base and loans_model with SQL...")
    for name, sql in read_named_queries(SQL_DIR / "02_build_modeling_table.sql").items():
        con.execute(sql)
        print(f"  ran {name}")

    print("Running exploration queries...")
    results = {}
    for name, sql in read_named_queries(SQL_DIR / "01_exploration.sql").items():
        df = con.sql(sql).df()
        df.to_csv(out / f"{name}.csv", index=False)
        results[name] = df
        print(f"\n--- {name} ---")
        print(df.head(15).to_string(index=False))

    bar_chart(results["q06_default_by_grade"], "grade",
              "Default rate by LendingClub grade (36-mo loans, 2012-2015)", FIG_DIR / "default_by_grade.png")
    fico = results["q07_default_by_fico_band"]
    fico = fico[fico["fico_band"] != "missing"].copy()
    fico["fico_band"] = fico["fico_band"].str.split(": ").str[1]
    bar_chart(fico, "fico_band", "Default rate by FICO band", FIG_DIR / "default_by_fico.png")
    con.close()
    print("\nExploration done. CSVs in results/exploration/, charts in figures/.")


if __name__ == "__main__":
    main()
