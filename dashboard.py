"""
dashboard.py - Live training monitor for PPO Racetrack.

Run in a SEPARATE terminal while train.py is running:
    python dashboard.py

Refreshes every 4 seconds.
"""
import csv
import os
import time

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np

matplotlib.rcParams["toolbar"] = "None"

METRICS_FILE = "training_metrics.csv"
REFRESH_SEC  = 4
SMOOTH_WIN   = 80
MAX_PLOT_PTS = 2000   # max points displayed on curves (downsample beyond this)

LEVEL_NAMES = [
    "L01 Discovery",      "L02 Free Circuit",    "L03 Solo Speed",
    "L04 Solo Precision", "L05 Solo Endurance",   "L06 First Contact",
    "L07 Overtaking",     "L08 Path Following",   "L09 1v1 Pressure",
    "L10 Light Traffic",  "L11 Slalom",           "L12 Moderate Traffic",
    "L13 Evasion",        "L14 Close Racing",     "L15 Dense Traffic",
    "L16 Survival",       "L17 Dominance",        "L18 Elite",
    "L19 Master",         "L20 Champion",
]
N = len(LEVEL_NAMES)

BG       = "#0f0f1a"
PANEL_BG = "#15152a"
CYAN     = "#00d4ff"
GREEN    = "#00ff88"
YELLOW   = "#ffd700"
RED      = "#ff4757"
PURPLE   = "#a29bfe"
GRAY     = "#636e72"
WHITE    = "#dfe6e9"


def load_csv():
    if not os.path.exists(METRICS_FILE):
        return None
    rows = []
    try:
        with open(METRICS_FILE, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    rows.append({
                        "step":        int(row["step"]),
                        "episode":     int(row["episode"]),
                        "level":       int(row["level"]),
                        "reward":      float(row["reward"]),
                        "best_reward": float(row["best_reward"]),
                        "epsilon":     float(row["epsilon"]),
                        "recovery":    int(row["recovery"]),
                    })
                except (ValueError, KeyError):
                    continue
    except Exception:
        return None
    if not rows:
        return None
    # Downsample for curves: keep at most MAX_PLOT_PTS points
    # but always keep the last points and recoveries/promotions
    if len(rows) > MAX_PLOT_PTS:
        step = len(rows) // MAX_PLOT_PTS
        important = {i for i, r in enumerate(rows) if r["recovery"]}
        # detect level changes
        for i in range(1, len(rows)):
            if rows[i]["level"] != rows[i-1]["level"]:
                important.add(i)
        sampled = list(range(0, len(rows), step)) + list(important)
        sampled = sorted(set(sampled))
        # always keep last 200 points for responsiveness
        tail = list(range(max(0, len(rows) - 200), len(rows)))
        sampled = sorted(set(sampled + tail))
        rows = [rows[i] for i in sampled]
    return rows


def smooth(arr, w):
    if len(arr) < w:
        return np.array(arr, dtype=float)
    return np.convolve(arr, np.ones(w) / w, mode="valid")


def stat_text(ax, x, y, label, value, color=WHITE, big=False):
    ax.text(x, y + 0.06, label, transform=ax.transAxes,
            color=GRAY, fontsize=8, va="bottom", ha="left")
    ax.text(x, y, value, transform=ax.transAxes,
            color=color, fontsize=22 if big else 14,
            fontweight="bold", va="bottom", ha="left",
            fontfamily="monospace")


def make_fig():
    fig = plt.figure(figsize=(17, 9), facecolor=BG)
    fig.canvas.manager.set_window_title("PPO Racetrack — Live Dashboard")

    # Layout:
    #  col 0 (narrow) : numeric stats
    #  col 1 (wide)   : reward curve
    #  col 2 (narrow) : per-level table
    gs = gridspec.GridSpec(3, 3, figure=fig,
                           width_ratios=[1.1, 2.2, 1.4],
                           height_ratios=[1, 1, 1],
                           hspace=0.55, wspace=0.35,
                           left=0.04, right=0.98,
                           top=0.91, bottom=0.06)

    axes = {
        "kpi":     fig.add_subplot(gs[:, 0]),        # left column: KPIs
        "reward":  fig.add_subplot(gs[0:2, 1]),      # reward curve
        "epsilon": fig.add_subplot(gs[2, 1]),        # entropy curve
        "table":   fig.add_subplot(gs[:, 2]),        # level table
    }
    for ax in axes.values():
        ax.set_facecolor(PANEL_BG)
        ax.tick_params(colors=GRAY, labelsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor("#2d2d4e")
    return fig, axes


def update(fig, axes, rows):
    steps    = [r["step"]        for r in rows]
    rewards  = [r["reward"]      for r in rows]
    bests    = [r["best_reward"] for r in rows]
    epsilons = [r["epsilon"]     for r in rows]
    levels   = [r["level"]       for r in rows]

    cur_lvl   = levels[-1]
    cur_eps   = epsilons[-1]
    cur_best  = bests[-1]
    n_ep      = rows[-1]["episode"]
    n_steps   = steps[-1]
    n_rec     = sum(r["recovery"] for r in rows)

    # Rewards on current level
    cur_rewards = [r["reward"] for r in rows if r["level"] == cur_lvl]
    cur_mean    = float(np.mean(cur_rewards)) if cur_rewards else 0.0
    cur_last    = rewards[-1]

    # ── KPIs ─────────────────────────────────────────────────────────────────
    ax = axes["kpi"]
    ax.cla(); ax.set_facecolor(PANEL_BG)
    ax.axis("off")
    ax.set_title("Overview", color=WHITE, fontsize=10,
                 fontweight="bold", pad=8, loc="left")

    # Current level — large and visible
    ax.text(0.05, 0.96, "CURRENT LEVEL", transform=ax.transAxes,
            color=GRAY, fontsize=8, va="top")
    ax.text(0.05, 0.90, f"L{cur_lvl + 1:02d}", transform=ax.transAxes,
            color=CYAN, fontsize=36, fontweight="bold", va="top",
            fontfamily="monospace")
    ax.text(0.05, 0.83, LEVEL_NAMES[cur_lvl], transform=ax.transAxes,
            color=CYAN, fontsize=9, va="top", alpha=0.85)

    # Curriculum progress bar
    pct = cur_lvl / (N - 1)
    ax.text(0.05, 0.78, "Curriculum progress", transform=ax.transAxes,
            color=GRAY, fontsize=8, va="top")
    bar_y = 0.745
    ax.add_patch(mpatches.FancyBboxPatch((0.05, bar_y), 0.88, 0.025,
        boxstyle="round,pad=0.005", linewidth=0,
        facecolor="#2d2d4e", transform=ax.transAxes))
    ax.add_patch(mpatches.FancyBboxPatch((0.05, bar_y), 0.88 * pct, 0.025,
        boxstyle="round,pad=0.005", linewidth=0,
        facecolor=CYAN, transform=ax.transAxes))
    ax.text(0.93, bar_y + 0.012, f"{cur_lvl + 1}/{N}",
            transform=ax.transAxes, color=WHITE, fontsize=7,
            va="center", ha="right")

    # Other KPIs
    entries = [
        (0.62, "BEST SCORE",         f"{cur_best:.1f}",      YELLOW),
        (0.52, "LAST EP REWARD",     f"{cur_last:.1f}",
                GREEN if cur_last >= cur_mean else RED),
        (0.42, "MEAN CURRENT LEVEL", f"{cur_mean:.1f}",      WHITE),
        (0.32, "ENTROPY",            f"{cur_eps:.4f}",       PURPLE),
        (0.22, "TOTAL EPISODES",     f"{n_ep:,}",            WHITE),
        (0.12, "TOTAL STEPS",        f"{n_steps:,}",         WHITE),
        (0.02, "RECOVERIES",         f"{n_rec}",
                RED if n_rec > 0 else GREEN),
    ]
    for y, label, val, color in entries:
        ax.text(0.05, y + 0.065, label, transform=ax.transAxes,
                color=GRAY, fontsize=7, va="bottom")
        ax.text(0.05, y, val, transform=ax.transAxes,
                color=color, fontsize=13, fontweight="bold",
                va="bottom", fontfamily="monospace")

    # ── Reward curve ─────────────────────────────────────────────────────────
    ax = axes["reward"]
    ax.cla(); ax.set_facecolor(PANEL_BG)

    # Background colored by level
    prev_l, prev_s = levels[0], steps[0]
    for i in range(1, len(levels)):
        if levels[i] != prev_l or i == len(levels) - 1:
            alpha = 0.07 + 0.015 * prev_l
            ax.axvspan(prev_s, steps[i], color=CYAN, alpha=min(alpha, 0.25))
            prev_l, prev_s = levels[i], steps[i]

    ax.plot(steps, rewards, color="#2d2d5e", lw=0.6, alpha=0.7)
    sm = smooth(rewards, SMOOTH_WIN)
    ax.plot(steps[len(steps) - len(sm):], sm, color=CYAN, lw=2.0,
            label=f"Smoothed ({SMOOTH_WIN} ep)")
    ax.plot(steps, bests, color=YELLOW, lw=1.2, ls="--", label="Best")

    # Promotion lines
    prev = levels[0]
    for i, lv in enumerate(levels):
        if lv != prev:
            ax.axvline(steps[i], color=GREEN, lw=0.9, alpha=0.8)
            ax.text(steps[i], ax.get_ylim()[1] if ax.get_ylim()[1] else 1,
                    f" L{lv+1}", color=GREEN, fontsize=6, va="top")
            prev = lv

    # Recovery lines
    for i, r in enumerate(rows):
        if r["recovery"]:
            ax.axvline(steps[i], color=RED, lw=0.9, alpha=0.6)

    ax.set_title("Reward per episode", color=WHITE, fontsize=10,
                 fontweight="bold", pad=6, loc="left")
    ax.set_ylabel("Reward", color=GRAY, fontsize=8)
    ax.legend(fontsize=7, facecolor=BG, labelcolor=WHITE,
              loc="upper left", framealpha=0.6)
    ax.tick_params(colors=GRAY)
    for sp in ax.spines.values(): sp.set_edgecolor("#2d2d4e")

    # ── Entropy curve ─────────────────────────────────────────────────────────
    ax = axes["epsilon"]
    ax.cla(); ax.set_facecolor(PANEL_BG)
    ax.plot(steps, epsilons, color=PURPLE, lw=1.8)
    ax.fill_between(steps, epsilons, alpha=0.12, color=PURPLE)
    ax.axhline(0.001, color=GRAY, lw=0.8, ls="--")   # target minimum value
    ax.set_ylim(0, 0.015)
    ax.set_title(f"Entropy / Exploration (ent_coef = {cur_eps:.4f})",
                 color=WHITE, fontsize=10, fontweight="bold", pad=6, loc="left")
    ax.set_xlabel("Steps", color=GRAY, fontsize=8)
    ax.tick_params(colors=GRAY)
    for sp in ax.spines.values(): sp.set_edgecolor("#2d2d4e")

    # ── Per-level table ───────────────────────────────────────────────────────
    ax = axes["table"]
    ax.cla(); ax.set_facecolor(PANEL_BG)
    ax.axis("off")
    ax.set_title("Results per level", color=WHITE, fontsize=10,
                 fontweight="bold", pad=8, loc="left")

    # Stats per level
    level_stats = {}
    for r in rows:
        lv = r["level"]
        if lv not in level_stats:
            level_stats[lv] = []
        level_stats[lv].append(r["reward"])

    # Header
    ax.text(0.02, 0.97, "Lv",   transform=ax.transAxes,
            color=GRAY, fontsize=7, va="top", fontweight="bold")
    ax.text(0.22, 0.97, "Mean", transform=ax.transAxes,
            color=GRAY, fontsize=7, va="top", fontweight="bold")
    ax.text(0.48, 0.97, "Max",  transform=ax.transAxes,
            color=GRAY, fontsize=7, va="top", fontweight="bold")
    ax.text(0.70, 0.97, "N ep", transform=ax.transAxes,
            color=GRAY, fontsize=7, va="top", fontweight="bold")
    ax.plot([0, 1], [0.955, 0.955], color="#2d2d4e", lw=0.8,
            transform=ax.transAxes, clip_on=False)

    row_h = 0.044
    for lv in range(N):
        y = 0.93 - lv * row_h
        if y < 0:
            break

        # Highlight current level
        if lv == cur_lvl:
            ax.add_patch(mpatches.FancyBboxPatch(
                (0.0, y - 0.005), 1.0, row_h,
                boxstyle="round,pad=0.002", linewidth=0,
                facecolor="#1e1e40", transform=ax.transAxes))

        stats = level_stats.get(lv)
        if stats:
            mean_r = float(np.mean(stats))
            max_r  = float(np.max(stats))
            n_ep_lv = len(stats)
            # Color: completed level / current level / not yet reached
            if lv < cur_lvl:
                col = GREEN
            elif lv == cur_lvl:
                col = CYAN
            else:
                col = GRAY

            ax.text(0.02, y + row_h * 0.3, f"L{lv+1:02d}", transform=ax.transAxes,
                    color=col, fontsize=7.5, va="bottom",
                    fontfamily="monospace", fontweight="bold")
            ax.text(0.22, y + row_h * 0.3, f"{mean_r:5.1f}", transform=ax.transAxes,
                    color=col, fontsize=7.5, va="bottom", fontfamily="monospace")
            ax.text(0.48, y + row_h * 0.3, f"{max_r:5.1f}", transform=ax.transAxes,
                    color=col, fontsize=7.5, va="bottom", fontfamily="monospace")
            ax.text(0.70, y + row_h * 0.3, f"{n_ep_lv:>5,}", transform=ax.transAxes,
                    color=col, fontsize=7.5, va="bottom", fontfamily="monospace")
        else:
            ax.text(0.02, y + row_h * 0.3, f"L{lv+1:02d}", transform=ax.transAxes,
                    color="#333355", fontsize=7.5, va="bottom",
                    fontfamily="monospace")
            ax.text(0.22, y + row_h * 0.3, "—", transform=ax.transAxes,
                    color="#333355", fontsize=7.5, va="bottom")

    # Global title
    fig.suptitle(
        f"PPO Racetrack   |   "
        f"Level: L{cur_lvl + 1:02d} {LEVEL_NAMES[cur_lvl]}   |   "
        f"{n_steps:,} steps   |   "
        f"{n_ep:,} episodes   |   "
        f"Best: {cur_best:.1f}",
        color=WHITE, fontsize=11, fontweight="bold", x=0.5,
    )


def main():
    print(f"Dashboard active — reading {METRICS_FILE}")
    print(f"Refreshing every {REFRESH_SEC}s.  Close the window to quit.")

    fig, axes = make_fig()

    # Initial waiting message
    for ax in axes.values():
        ax.text(0.5, 0.5, f"Waiting for {METRICS_FILE} ...",
                transform=ax.transAxes, color=GRAY, fontsize=10,
                ha="center", va="center")

    def on_timer():
        rows = load_csv()
        if rows:
            try:
                update(fig, axes, rows)
                fig.canvas.draw_idle()
            except Exception as e:
                print(f"[WARN] {e}")

    timer = fig.canvas.new_timer(interval=REFRESH_SEC * 1000)
    timer.add_callback(on_timer)
    timer.start()

    try:
        plt.show(block=True)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        timer.stop()
        plt.close("all")
        print("Dashboard closed.")


if __name__ == "__main__":
    main()
