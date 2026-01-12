import math
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path(__file__).parent / "movies_by_genre_decade_corrected_median"
EXCLUDED_DECADES = {"1900s", "1910s", "1920s"}
SUMMARY_CSV = Path(__file__).parent / "strategy_by_company.csv"
PLOT_SCATTER = Path(__file__).parent / "strategy_scatter.png"
PLOT_COUNTS = Path(__file__).parent / "strategy_counts.png"
PLOT_ROI_BOX = Path(__file__).parent / "strategy_roi_box.png"
PLOT_BUDGET_HIST = Path(__file__).parent / "strategy_budget_hist.png"
PLOT_TOP_ROI = Path(__file__).parent / "strategy_top_roi.png"

COLORS = {
    "Tentpole": "#d62728",
    "Money Printer": "#2ca02c",
    "Prestige": "#1f77b4",
    "Global Contender": "#ff7f0e",
    "Hidden Gem": "#9467bd",
    "Crowd Pleaser": "#e377c2",
    "Unclassified": "#7f7f7f",
}


def load_all_movies(data_dir: Path) -> pd.DataFrame:
    frames = []
    for decade_dir in data_dir.iterdir():
        if not decade_dir.is_dir() or decade_dir.name in EXCLUDED_DECADES:
            continue
        for csv_path in decade_dir.glob("*.csv"):
            frames.append(pd.read_csv(csv_path))
    if not frames:
        raise RuntimeError("No data files found outside excluded decades.")
    df = pd.concat(frames, ignore_index=True)
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    df["year"] = df["release_date"].dt.year
    df = df[df["year"].notna() & (df["year"] >= 1930)]
    df = df.drop_duplicates(subset="id", keep="first")
    df.loc[df["budget"] <= 0, "budget"] = pd.NA
    df.loc[df["revenue"] <= 0, "revenue"] = pd.NA
    df["roi"] = (df["revenue"] - df["budget"]) / df["budget"]
    return df


def explode_companies(df: pd.DataFrame) -> pd.DataFrame:
    # Split production companies into rows, trimming whitespace.
    df = df.copy()
    df["production_companies"] = df["production_companies"].fillna("")
    df["production_companies"] = df["production_companies"].str.split(",")
    df = df.explode("production_companies")
    df["production_companies"] = df["production_companies"].str.strip()
    df = df[df["production_companies"] != ""]
    return df


def classify_strategy(avg_budget: float, avg_revenue: float, avg_roi: float, avg_vote: float) -> str:
    if pd.isna(avg_budget) or pd.isna(avg_revenue) or pd.isna(avg_roi):
        return "Unclassified"

    vote_val = avg_vote if not pd.isna(avg_vote) else 6.5

    # Tentpole: Massive budgets, blockbuster revenues, franchise potential
    tentpole = (
        (avg_budget >= 150_000_000 and avg_revenue >= 400_000_000)
        or (avg_budget >= 120_000_000 and avg_revenue >= 250_000_000 and avg_roi >= 0.5)
        or (avg_budget >= 80_000_000 and avg_revenue >= 500_000_000 and avg_roi >= 1.0)
    )
    if tentpole:
        return "Tentpole"

    # Money Printer: Low budget, exceptional ROI, high profitability
    money_printer = (
        (avg_budget < 10_000_000 and avg_roi >= 8)
        or (avg_budget < 20_000_000 and avg_roi >= 3)
        or (avg_budget < 30_000_000 and avg_roi >= 1.5 and vote_val >= 6.0)
    )
    if money_printer:
        return "Money Printer"

    # Global Contender: High budget, very high revenue, strong international appeal
    global_contender = (
        (avg_budget >= 70_000_000 and avg_revenue >= 200_000_000 and avg_roi >= 0.8)
        or (avg_budget >= 50_000_000 and avg_revenue >= 300_000_000)
    )
    if global_contender:
        return "Global Contender"

    # Crowd Pleaser: Moderate budget, strong revenue, high audience appeal
    crowd_pleaser = (
        (30_000_000 <= avg_budget <= 80_000_000 and avg_revenue >= 100_000_000 and vote_val >= 6.5)
        or (20_000_000 <= avg_budget <= 70_000_000 and avg_roi >= 1.5 and vote_val >= 6.8)
        or (avg_budget <= 50_000_000 and avg_revenue >= 150_000_000 and vote_val >= 6.3)
    )
    if crowd_pleaser:
        return "Crowd Pleaser"

    # Prestige: Mid budgets, artistic quality, awards potential, critical acclaim
    prestige = (
        (15_000_000 <= avg_budget <= 80_000_000 and vote_val >= 7.2 and avg_roi >= 0.3)
        or (20_000_000 <= avg_budget <= 60_000_000 and 0.4 <= avg_roi <= 6 and vote_val >= 6.8)
        or (10_000_000 <= avg_budget <= 50_000_000 and vote_val >= 7.5)
    )
    if prestige:
        return "Prestige"

    # Hidden Gem: Low to moderate budget, excellent quality, niche appeal
    hidden_gem = (
        (avg_budget < 15_000_000 and vote_val >= 7.0 and avg_roi >= 0.5)
        or (avg_budget < 25_000_000 and vote_val >= 7.5)
        or (avg_budget < 20_000_000 and vote_val >= 6.8 and avg_roi >= 1.0)
    )
    if hidden_gem:
        return "Hidden Gem"

    # Fallback: assign to nearest centroid based on distance in budget/log space, ROI, votes
    log_budget = math.log(max(avg_budget, 1))
    candidates = [
        ("Tentpole", math.log(150_000_000), 2.5, 6.8),
        ("Money Printer", math.log(8_000_000), 5.0, 6.5),
        ("Global Contender", math.log(70_000_000), 2.0, 6.5),
        ("Crowd Pleaser", math.log(40_000_000), 2.0, 6.8),
        ("Prestige", math.log(35_000_000), 1.2, 7.3),
        ("Hidden Gem", math.log(12_000_000), 1.5, 7.2),
    ]
    best = None
    best_dist = float("inf")
    for name, cb, croi, cvote in candidates:
        dist = (log_budget - cb) ** 2 + 0.5 * (avg_roi - croi) ** 2 + 0.2 * (vote_val - cvote) ** 2
        if dist < best_dist:
            best = name
            best_dist = dist
    return best if best is not None else "Unclassified"


def build_company_summary(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby("production_companies")
        .agg(
            movies=("id", "count"),
            avg_budget=("budget", "mean"),
            avg_revenue=("revenue", "mean"),
            avg_roi=("roi", "mean"),
            avg_vote=("vote_average", "mean"),
        )
        .reset_index()
    )
    grouped["strategy"] = grouped.apply(
        lambda row: classify_strategy(row.avg_budget, row.avg_revenue, row.avg_roi, row.avg_vote), axis=1
    )
    return grouped.sort_values(["strategy", "movies"], ascending=[True, False])


def plot_scatter(summary: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    strategies = summary["strategy"].unique()
    for strat in strategies:
        subset = summary[summary["strategy"] == strat]
        ax.scatter(
            subset["avg_budget"],
            subset["avg_roi"],
            alpha=0.7,
            label=f"{strat} ({len(subset)})",
            c=COLORS.get(strat, "#7f7f7f"),
            edgecolor="white",
            linewidth=0.5,
        )
    # Highlight top companies per strategy.
    for strat in [s for s in strategies if s != "Unclassified"]:
        subset = summary[summary["strategy"] == strat]
        top = subset.sort_values("movies", ascending=False).head(5)
        for _, row in top.iterrows():
            ax.annotate(
                row["production_companies"],
                (row["avg_budget"], row["avg_roi"]),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=8,
                color=COLORS.get(strat, "black"),
            )

    ax.set_xscale("log")
    ax.set_xlabel("Average Budget (log scale)")
    ax.set_ylabel("Average ROI (x)")
    ax.set_title("Production Company Strategy Positioning")
    ax.legend(frameon=False)
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_counts(summary: pd.DataFrame, path: Path) -> None:
    counts = summary["strategy"].value_counts().reset_index()
    counts.columns = ["strategy", "companies"]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(counts["strategy"], counts["companies"], color=[COLORS.get(s, "#7f7f7f") for s in counts["strategy"]])
    ax.bar_label(bars, padding=3, fontsize=9)
    ax.set_ylabel("Number of Companies")
    ax.set_title("Company Counts by Strategy")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_roi_box(summary: pd.DataFrame, path: Path) -> None:
    subset = summary[summary["strategy"] != "Unclassified"].copy()
    subset = subset.dropna(subset=["avg_roi"])
    fig, ax = plt.subplots(figsize=(8, 5))
    box = subset.boxplot(column="avg_roi", by="strategy", ax=ax, grid=False, patch_artist=True)
    for patch, strat in zip(box.artists, subset["strategy"].unique()):
        patch.set_facecolor(COLORS.get(strat, "#7f7f7f"))
    ax.set_yscale("log")
    ax.set_ylabel("Average ROI (log scale)")
    ax.set_title("ROI Distribution by Strategy")
    plt.suptitle("")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_budget_hist(summary: pd.DataFrame, path: Path) -> None:
    subset = summary[summary["strategy"] != "Unclassified"].copy()
    subset = subset.dropna(subset=["avg_budget"])
    strategies = subset["strategy"].unique()
    fig, axes = plt.subplots(len(strategies), 1, figsize=(9, 3 * len(strategies)), sharex=True)
    if len(strategies) == 1:
        axes = [axes]
    for ax, strat in zip(axes, strategies):
        strat_df = subset[subset["strategy"] == strat]
        ax.hist(strat_df["avg_budget"], bins=30, color=COLORS.get(strat, "#7f7f7f"), alpha=0.75)
        ax.set_xscale("log")
        ax.set_ylabel("Count")
        ax.set_title(f"Budget distribution: {strat}")
    axes[-1].set_xlabel("Average Budget (log scale)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_top_roi(summary: pd.DataFrame, path: Path, top_n: int = 10) -> None:
    subset = summary[summary["strategy"] != "Unclassified"].copy()
    subset = subset.dropna(subset=["avg_roi"])
    strategies = subset["strategy"].unique()
    fig, axes = plt.subplots(len(strategies), 1, figsize=(10, 3.5 * len(strategies)))
    if len(strategies) == 1:
        axes = [axes]
    for ax, strat in zip(axes, strategies):
        strat_df = subset[subset["strategy"] == strat].nlargest(top_n, "avg_roi")
        ax.barh(strat_df["production_companies"], strat_df["avg_roi"], color=COLORS.get(strat, "#7f7f7f"), alpha=0.8)
        ax.set_xlabel("Average ROI (x)")
        ax.set_title(f"Top {top_n} ROI companies: {strat}")
        ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    movies = load_all_movies(DATA_DIR)
    exploded = explode_companies(movies)
    summary = build_company_summary(exploded)
    summary.to_csv(SUMMARY_CSV, index=False)
    plot_scatter(summary, PLOT_SCATTER)
    plot_counts(summary, PLOT_COUNTS)
    plot_roi_box(summary, PLOT_ROI_BOX)
    plot_budget_hist(summary, PLOT_BUDGET_HIST)
    plot_top_roi(summary, PLOT_TOP_ROI)
    # Quick console preview
    preview = summary[summary["strategy"] != "Unclassified"].head(15)
    with pd.option_context("display.max_rows", None, "display.max_columns", None):
        print(preview)
    counts = summary["strategy"].value_counts()
    print("\nStrategy counts:")
    for strat, cnt in counts.items():
        print(f"- {strat}: {cnt}")
    print(f"\nSaved summary to {SUMMARY_CSV}")
    print("Saved plots:")
    print(f"- Scatter: {PLOT_SCATTER}")
    print(f"- Counts: {PLOT_COUNTS}")
    print(f"- ROI boxplot: {PLOT_ROI_BOX}")
    print(f"- Budget histogram: {PLOT_BUDGET_HIST}")
    print(f"- Top ROI bars: {PLOT_TOP_ROI}")


if __name__ == "__main__":
    main()
