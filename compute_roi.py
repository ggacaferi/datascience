import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent / "movies_by_genre_decade_corrected"
EXCLUDED_DECADES = {"1900s", "1910s", "1920s"}
OUTPUT_PATH = Path(__file__).parent / "movies_roi.csv"


def load_movies(data_dir: Path) -> pd.DataFrame:
    """Load all corrected per-genre/decade CSV files except excluded decades."""
    frames = []
    for decade_dir in data_dir.iterdir():
        if not decade_dir.is_dir() or decade_dir.name in EXCLUDED_DECADES:
            continue
        for csv_path in decade_dir.glob("*.csv"):
            frames.append(pd.read_csv(csv_path))
    if not frames:
        raise RuntimeError("No data files found outside excluded decades.")
    return pd.concat(frames, ignore_index=True)


def compute_roi(df: pd.DataFrame) -> pd.DataFrame:
    """Compute ROI per film, dropping duplicates by id and excluding zero/negative budgets."""
    df = df.copy()
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    df["year"] = df["release_date"].dt.year

    # Keep only movies with a valid year from 1930 onward.
    df = df[df["year"].notna() & (df["year"] >= 1930)]

    # Drop duplicate movie ids that appear in multiple genre files.
    df = df.drop_duplicates(subset="id", keep="first")

    # ROI: (revenue - budget) / budget. Undefined when budget <= 0 or missing.
    df.loc[df["budget"] <= 0, "budget"] = pd.NA
    df["roi"] = (df["revenue"] - df["budget"]) / df["budget"]
    df["roi_pct"] = df["roi"] * 100

    # Select relevant columns for output.
    columns = [
        "id",
        "title",
        "release_date",
        "year",
        "decade_label",
        "budget",
        "revenue",
        "roi",
        "roi_pct",
        "genres",
    ]
    return df[columns]


def main() -> None:
    all_movies = load_movies(DATA_DIR)
    roi_df = compute_roi(all_movies)
    roi_df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved ROI for {len(roi_df)} films to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
