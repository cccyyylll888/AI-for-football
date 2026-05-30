"""
Generate small, reproducible demo figures for a football AI research note.

The examples are intentionally lightweight: they use synthetic data so the
figures can be regenerated without private match/event/tracking feeds.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches
from scipy.special import expit
from scipy.stats import poisson
from sklearn.linear_model import LogisticRegression


OUT = Path("demo_assets")
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(20260530)


def draw_pitch(ax, line_color="#4d4d4d", lw=1.2):
    """Draw a StatsBomb-style 120x80 pitch."""
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 80)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.add_patch(patches.Rectangle((0, 0), 120, 80, fill=False, ec=line_color, lw=lw))
    ax.plot([60, 60], [0, 80], color=line_color, lw=lw)
    ax.add_patch(patches.Circle((60, 40), 9.15, fill=False, ec=line_color, lw=lw))
    ax.add_patch(patches.Rectangle((0, 18), 18, 44, fill=False, ec=line_color, lw=lw))
    ax.add_patch(patches.Rectangle((102, 18), 18, 44, fill=False, ec=line_color, lw=lw))
    ax.add_patch(patches.Rectangle((0, 30), 6, 20, fill=False, ec=line_color, lw=lw))
    ax.add_patch(patches.Rectangle((114, 30), 6, 20, fill=False, ec=line_color, lw=lw))
    ax.scatter([12, 108], [40, 40], s=8, color=line_color)


def poisson_score_matrix():
    """Classic independent Poisson scoreline model."""
    home_lambda = 1.65
    away_lambda = 1.05
    max_goals = 7
    home_probs = poisson.pmf(np.arange(max_goals + 1), home_lambda)
    away_probs = poisson.pmf(np.arange(max_goals + 1), away_lambda)
    matrix = np.outer(home_probs, away_probs)

    p_home = np.tril(matrix, -1).sum()
    p_draw = np.trace(matrix)
    p_away = np.triu(matrix, 1).sum()

    fig, ax = plt.subplots(figsize=(7.8, 6.2))
    im = ax.imshow(matrix, cmap="viridis")
    ax.set_title(
        f"Poisson score matrix: home {home_lambda:.2f} vs away {away_lambda:.2f}\n"
        f"P(H/D/A) = {p_home:.2%} / {p_draw:.2%} / {p_away:.2%}",
        fontsize=12,
    )
    ax.set_xlabel("Away goals")
    ax.set_ylabel("Home goals")
    ax.set_xticks(range(max_goals + 1))
    ax.set_yticks(range(max_goals + 1))
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            ax.text(j, i, f"{matrix[i, j]:.2%}", ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Score probability")
    fig.tight_layout()
    fig.savefig(OUT / "demo_poisson_score_matrix.png", dpi=180)
    plt.close(fig)


def xg_shot_map():
    """Train a tiny xG-style logistic model on synthetic shots and plot chances."""
    n = 420
    x = RNG.uniform(72, 118, n)
    y = np.clip(RNG.normal(40, 18, n), 2, 78)
    goal_x, goal_y = 120, 40
    distance = np.sqrt((goal_x - x) ** 2 + (goal_y - y) ** 2)
    angle = np.arctan2(7.32 * (goal_x - x), (goal_x - x) ** 2 + (goal_y - y) ** 2 - (7.32 / 2) ** 2)
    angle = np.abs(angle)
    header = RNG.binomial(1, 0.22, n)
    pressure = RNG.binomial(1, 0.38, n)
    logit = -1.15 - 0.105 * distance + 1.85 * angle - 0.75 * header - 0.55 * pressure
    goal = RNG.binomial(1, expit(logit))

    X = np.column_stack([distance, angle, header, pressure])
    model = LogisticRegression(max_iter=1000).fit(X, goal)
    xg = model.predict_proba(X)[:, 1]

    fig, ax = plt.subplots(figsize=(9, 6))
    draw_pitch(ax, line_color="#2f3a3a")
    ax.set_facecolor("#f6faf6")
    sizes = 50 + 950 * xg
    sc = ax.scatter(x, y, c=xg, s=sizes, cmap="magma_r", alpha=0.82, edgecolors="white", linewidths=0.5)
    ax.scatter(x[goal == 1], y[goal == 1], marker="*", s=140, c="#0b1320", edgecolors="white", linewidths=0.6, label="Goal")
    ax.set_title("xG demo: logistic shot-quality model on synthetic events", fontsize=13)
    ax.text(3, 76, f"Observed goals: {goal.sum()}   Total xG: {xg.sum():.1f}", fontsize=10, color="#1f2937")
    ax.legend(loc="lower left", frameon=False)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Predicted xG")
    fig.tight_layout()
    fig.savefig(OUT / "demo_xg_shot_map.png", dpi=180)
    plt.close(fig)


def lstm_sequence_illustration():
    """Illustrate sequence modelling for team form and predicted outcome."""
    matches = np.arange(1, 21)
    rolling_xg_diff = np.cumsum(RNG.normal(0.06, 0.32, len(matches)))
    availability = np.clip(0.82 + RNG.normal(0, 0.08, len(matches)), 0.55, 1.0)
    opponent_strength = np.clip(0.55 + RNG.normal(0, 0.12, len(matches)), 0.25, 0.9)
    signal = 0.9 * rolling_xg_diff + 1.1 * availability - 1.2 * opponent_strength
    p_win = expit(signal - signal.mean())

    fig, ax = plt.subplots(figsize=(9, 5.3))
    ax.plot(matches, p_win, color="#005f73", lw=2.6, label="LSTM-style P(win)")
    ax.bar(matches, rolling_xg_diff, color=np.where(rolling_xg_diff >= 0, "#94d2bd", "#ee9b00"), alpha=0.6, label="Rolling xG diff")
    ax.scatter(matches, availability, c="#9b2226", s=40, label="Availability feature")
    ax.set_ylim(-1.6, 1.25)
    ax.set_xlabel("Recent match index")
    ax.set_title("Sequence demo: recent-form tensors feeding an LSTM/GRU classifier", fontsize=13)
    ax.axhline(0, color="#53636a", lw=0.8)
    ax.legend(ncol=3, frameon=False, loc="upper left")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "demo_lstm_sequence.png", dpi=180)
    plt.close(fig)


def rl_policy_map():
    """Toy tactical value map for RL/MARL possession decisions."""
    xs = np.linspace(6, 114, 19)
    ys = np.linspace(6, 74, 13)
    X, Y = np.meshgrid(xs, ys)
    distance_to_goal = np.sqrt((120 - X) ** 2 + (40 - Y) ** 2)
    centrality = np.exp(-((Y - 40) ** 2) / 450)
    value = expit(2.3 - 0.045 * distance_to_goal + 1.1 * centrality)

    d_goal_x = 120 - X
    d_goal_y = 40 - Y
    norm = np.sqrt(d_goal_x**2 + d_goal_y**2) + 1e-8
    U = d_goal_x / norm * (0.7 + value)
    V = d_goal_y / norm * (0.7 + value)

    fig, ax = plt.subplots(figsize=(9, 6))
    draw_pitch(ax, line_color="#374151")
    ax.set_facecolor("#f7fbff")
    contour = ax.contourf(X, Y, value, levels=14, cmap="YlGnBu", alpha=0.86)
    ax.quiver(X, Y, U, V, color="#111827", alpha=0.68, scale=40, width=0.003)
    ax.set_title("RL tactical demo: value function and preferred possession directions", fontsize=13)
    cbar = fig.colorbar(contour, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Estimated state value")
    fig.tight_layout()
    fig.savefig(OUT / "demo_rl_tactical_value.png", dpi=180)
    plt.close(fig)


def tactic_corner_demo():
    """A simplified set-piece recommendation picture inspired by GNN set-piece tools."""
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    draw_pitch(ax, line_color="#39424e")
    ax.set_facecolor("#fbfaf4")

    attackers = np.array([[111, 57], [107, 50], [103, 43], [109, 35], [99, 30]])
    defenders = np.array([[110, 52], [105, 47], [101, 38], [106, 31], [96, 36], [115, 40]])
    corner = np.array([120, 80])
    target = attackers[1]

    ax.scatter(defenders[:, 0], defenders[:, 1], s=130, c="#1f2937", marker="s", label="Defenders")
    ax.scatter(attackers[:, 0], attackers[:, 1], s=150, c="#d95f02", marker="o", edgecolors="white", lw=0.8, label="Attackers")
    ax.scatter([corner[0]], [corner[1]], s=120, c="#006d77", marker="*", label="Corner")
    ax.annotate("", xy=target, xytext=corner, arrowprops=dict(arrowstyle="->", lw=2.8, color="#006d77"))
    ax.add_patch(patches.Circle(target, 7.5, fill=False, ec="#006d77", lw=1.6, ls="--"))
    ax.text(74, 72, "Recommended target zone\nhigher first-contact probability", fontsize=10, color="#164e63")
    ax.set_title("Set-piece AI demo: candidate corner-kick recommendation", fontsize=13)
    ax.legend(loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "demo_tacticai_corner.png", dpi=180)
    plt.close(fig)


def model_results_chart():
    """Comparison chart of selected reported metrics with incompatible task definitions."""
    labels = [
        "Elo baseline\nWinner12",
        "XGBoost baseline\nWinner12",
        "LSTM\nin-match study",
        "TacticAI\ntop-3 receiver",
        "TacticAI\nexpert preference",
        "Winner12\nlocal paper",
    ]
    values = [51.2, 58.1, 58.3, 78.2, 90.0, 85.9]
    notes = [
        "accuracy",
        "accuracy",
        "3-way accuracy",
        "top-3 acc.",
        "preference",
        "accuracy",
    ]

    fig, ax = plt.subplots(figsize=(9, 5.4))
    colors = ["#52796f", "#84a98c", "#f2cc8f", "#e07a5f", "#3d405b", "#006d77"]
    bars = ax.bar(labels, values, color=colors)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Reported metric (%)")
    ax.set_title("Reported outcomes are task-specific: do not compare as one leaderboard", fontsize=13)
    for bar, value, note in zip(bars, values, notes):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1.2, f"{value:g}\n{note}", ha="center", va="bottom", fontsize=9)
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    fig.savefig(OUT / "demo_method_results_chart.png", dpi=180)
    plt.close(fig)


def main():
    poisson_score_matrix()
    xg_shot_map()
    lstm_sequence_illustration()
    rl_policy_map()
    tactic_corner_demo()
    model_results_chart()
    print(f"Generated demo images in {OUT.resolve()}")


if __name__ == "__main__":
    main()
