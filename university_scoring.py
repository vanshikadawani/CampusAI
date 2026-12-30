import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = "data/universities.csv"
RESULTS_DIR = "results"

WEIGHTS = { #here it defines that hw much inportance should be given to particular feature
    "f1_engg_score": 0.40,      # NIRF 2025 Engineering Score (40%)
    "f2_univ_score": 0.25,      # NIRF 2025 University Standing (25%)
    "f3_rank_score": 0.20,      # Inverse Engineering Rank (20%)
    "f4_momentum_score": 0.15,  # YoY Growth 2024 -> 2025 (15%)
}

LABELS = {
    "f1_engg_score": "Engg Score 2025 (40%)",
    "f2_univ_score": "Univ Standing 2025 (25%)",
    "f3_rank_score": "Engg Rank 2025 (20%)",
    "f4_momentum_score": "YoY Momentum (15%)",
}


def compute_rankings(df):
    """Recalculate weighted composite score (0-100) and assign ranks."""
    for col in WEIGHTS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df["composite_score"] = sum(df[col] * w for col, w in WEIGHTS.items()).round(2)
    df = df.sort_values("composite_score", ascending=False).reset_index(drop=True)
    df["final_rank"] = df.index + 1
    return df


def save_charts(df):
    """Save Top 10 ranking bar chart and Top 5 stacked breakdown chart."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # Chart 1: Top 10 Universities
    top10 = df.head(10).sort_values("composite_score", ascending=True)
    plt.figure(figsize=(10, 6))
    bars = plt.barh(top10["university"], top10["composite_score"], color="#2C6E9B")
    plt.title("Top 10 Private Indian Universities — AI-Enabled Campus Fit (Public Data)", fontsize=12, fontweight="bold")
    plt.xlabel("Composite Score (out of 100)")
    plt.xlim(0, 100)
    for bar in bars:
        width = bar.get_width()
        plt.text(width + 1, bar.get_y() + bar.get_height() / 2, f"{width:.2f}", va="center", fontsize=9)
    plt.tight_layout()
    chart1_path = os.path.join(RESULTS_DIR, "top_10_universities.png")
    plt.savefig(chart1_path, dpi=150)
    plt.close()

    # Chart 2: Top 5 Breakdown by Feature
    top5 = df.head(5).copy()
    contrib = pd.DataFrame(
        {LABELS[col]: (top5[col] * w).values for col, w in WEIGHTS.items()},
        index=top5["university"].str.slice(0, 35),
    )

    ax = contrib.plot(kind="barh", stacked=True, figsize=(11, 5.5), colormap="tab20c")
    ax.invert_yaxis()
    plt.title("Top 5 Universities — Weighted Score Breakdown", fontsize=12, fontweight="bold")
    plt.xlabel("Weighted Points (out of 100)")
    plt.xlim(0, 100)
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
    plt.tight_layout()
    chart2_path = os.path.join(RESULTS_DIR, "top_5_score_breakdown.png")
    plt.savefig(chart2_path, dpi=150)
    plt.close()

    print(f"Saved charts:\n  - {chart1_path}\n  - {chart2_path}")


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    ranked_df = compute_rankings(df)

    output_csv = os.path.join(RESULTS_DIR, "university_rankings.csv")
    ranked_df.to_csv(output_csv, index=False)

    print("=" * 70)
    print("TOP 10 PRIVATE INDIAN UNIVERSITIES (PUBLIC DATA — OUT OF 100)")
    print("=" * 70)
    print(ranked_df[["final_rank", "university", "city", "composite_score"]].head(10).to_string(index=False))
    print(f"\nSaved full rankings to: {output_csv}")

    save_charts(ranked_df)