"""Render the pre-specified contrasts and their uncertainty."""
import matplotlib.pyplot as plt


def comparison(tables):
    metrics = tables["policies"].query("estimator == 'DR'").set_index("policy")
    lines = ["none", "womens", "mens", "personalized"]
    vals = metrics.loc[lines, "mean"].to_numpy()
    groups = ["No email", "Women's creative", "Men's creative", "Personalized"]
    tags = ["Personalized vs fixed", "Personalized vs none", "Fixed vs none"]
    intervals = tables["contrasts"].query("estimator == 'DR'")[["difference", "ci_low", "ci_high"]].values
    title = "Does personalization beat a single email?"
    note = "HILLSTROM    /    32,000 held-out customers    /    3 randomized arms    /    14-day spend"
    left_title, right_title = "Policy value  ·  USD per customer", "Paired revenue difference  ·  USD"
    lrange, rrange = (0.65, 1.82), (-.31, 1.42)
    left_ticks, right_ticks = [.75, 1, 1.25, 1.5, 1.75], [-.25, 0, .25, .5, .75, 1, 1.25]
    bottom = "Higher is better. The fixed policy uses the men's creative for everyone, selected on training data alone."
    suffix = "Doubly robust estimates  /  pointwise 95% intervals  /  zero contact cost"
    lfmt = lambda n: f"{n:.3f}"
    ink, muted, accent, grid = "#102d40", "#536979", "#006f69", "#dbe6e8"
    fig = plt.figure(figsize=(12, 5.45), facecolor="#fcfdfc")
    ax = fig.add_axes([.173, .236, .265, .46])
    bx = fig.add_axes([.685, .236, .275, .46])
    fig.text(.035, .91, title, size=22, weight="bold", color=ink)
    fig.text(.035, .832, note, size=10.5, color=muted)
    fig.text(.035, .733, left_title, size=12, color=ink, weight="bold")
    fig.text(.499, .733, right_title, size=12, color=ink, weight="bold")
    for a, labels, limits, ticks in [(ax, groups, lrange, left_ticks), (bx, tags, rrange, right_ticks)]:
        a.set_facecolor("none")
        a.set_xlim(*limits)
        a.set_ylim(len(labels) - .45, -.7)
        a.set_yticks(range(len(labels)), labels)
        a.set_xticks(ticks)
        a.tick_params(length=0, colors=muted, labelsize=9, pad=7)
        a.tick_params(axis="y", colors=ink, labelsize=10)
        a.spines[:].set_visible(False)
        a.grid(axis="x", color=grid, lw=.8)
        a.set_axisbelow(True)
    for j, val in enumerate(vals):
        col = accent if j == len(vals) - 1 else muted
        ax.scatter(val, j, color=col, s=80)
        ax.annotate(lfmt(val), (val, j), xytext=(11, -4), textcoords="offset points",
                    color=col, weight="bold", fontsize=10)
    bx.axvline(0, color=ink, lw=1, ls="--")
    for j, (val, lo, hi) in enumerate(intervals):
        col = accent if j == 0 else muted
        bx.hlines(j, lo, hi, color=col, lw=2.4)
        bx.vlines([lo, hi], j - .075, j + .075, color=col, lw=1.4)
        bx.scatter(val, j, s=65, color=col, zorder=4, edgecolors="white")
        bx.annotate(f"{val:+.3f}  [{lo:+.3f}, {hi:+.3f}]", (.51, j),
                    xycoords=("axes fraction", "data"), xytext=(0, 11),
                    textcoords="offset points", ha="center", color=col,
                    weight="bold" if j == 0 else "normal", fontsize=9.5,
                    bbox=dict(facecolor="#fcfdfc", edgecolor="none", pad=1))
    fig.text(.035, .099, bottom, size=10.5, color=ink)
    fig.text(.035, .039, suffix, size=9, color=muted)
    return fig
