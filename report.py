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


def budget_chart(tables):
    """Compare the value of equal-size mailing lists and its two components."""
    rows = tables["budgets"].query("estimator == 'DR'").sort_values("percent")
    ink, gray, teal, bronze = "#102d40", "#536979", "#006f69", "#a34b17"
    fig = plt.figure(figsize=(12, 6), facecolor="#fcfdfc")
    fig.text(.035, .91, "Who gets the email, and which offer do they see?",
             fontsize=20, weight="bold", color=ink)
    fig.text(.035, .838, "HILLSTROM    /    Equal send counts within each comparison    /    USD per eligible customer over 14 days",
             color=gray, fontsize=10.5)
    fig.text(.035, .74, "Gain over random recipients", weight="bold", color=ink, size=12)
    fig.text(.575, .74, "How the gain breaks down", weight="bold", color=ink, size=12)
    left = fig.add_axes([.113, .245, .389, .425])
    right = fig.add_axes([.608, .245, .341, .425])
    pct = rows.percent.to_list()
    for ax, ticks in ((left, [-.4, -.2, 0, .2, .4]), (right, [-.08, -.04, 0, .04, .08])):
        ax.set_facecolor("none")
        ax.set_ylim(len(pct) - .46, -.54)
        ax.set_xticks(ticks, [f"{x:+.2f}" if x else "0" for x in ticks])
        ax.set_yticks(range(len(pct)), [f"{n}%" for n in pct])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=10, pad=7, colors=gray)
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=.8, color="#dbe6e8")
        ax.axvline(0, color=ink, lw=1, ls="--")
    left.set_xlim(-.455, .455)
    right.set_xlim(-.09, .09)
    for y, r in enumerate(rows.itertuples()):
        left.hlines(y, r.low, r.high, color=teal, lw=2)
        left.vlines([r.low, r.high], y - .075, y + .075, color=teal, lw=1.5)
        left.scatter(r.total, y, s=65, color=teal, edgecolor="white", zorder=3)
        left.annotate(f"{r.total:+.3f}", (r.total, y), xytext=(0, 9),
                      textcoords="offset points", ha="center", fontsize=9, color=ink)
    for name, shift, color, label in (("selection", -.145, bronze, "Recipient selection"),
                                      ("creative", .145, teal, "Offer choice")):
        right.barh([i + shift for i in range(len(pct))], rows[name], height=.22,
                   color=color, label=label)
    right.legend(ncol=2, loc="upper center", bbox_to_anchor=(.49, -.13),
                 fontsize=9.4, handlelength=1.3, frameon=False, labelcolor=ink)
    fig.text(.035, .108, "Rows show the share contacted. Both components use the same ranked list. At 100%, everyone is selected.",
             color=ink, fontsize=10.4)
    fig.text(.035, .05, "The left panel shows approximate 95% Bonferroni intervals across five budgets. The right panel uses a finer scale.",
             color=gray, fontsize=9.4)
    return fig


def history_chart(tables):
    """Show four policy values and the paired change on each training split."""
    history = tables["history"]
    gaps = history.pivot(index="seed", columns="estimator", values="delta").sort_index()
    first = history.query("estimator == 'DR'").sort_values("seed").iloc[0]
    ink, gray, teal, bronze = "#102d40", "#536979", "#006f69", "#a34b17"
    fig = plt.figure(figsize=(12, 6.5), facecolor="#fcfdfc")
    fig.text(.035, .913, "Should past spending decide who gets an email?",
             size=19, weight="bold", color=ink)
    fig.text(.035, .849, f"HILLSTROM    /    {first.sent:,.0f} emails per policy    /    14-day revenue in USD per eligible customer",
             color=gray, size=10.5)
    fig.text(.035, .755, "Four ways to run the campaign", size=12, weight="bold", color=ink)
    fig.text(.035, .706, "First split, doubly robust estimates", size=10, color=gray)
    fig.text(.55, .755, "Change across ten splits", size=12, weight="bold", color=ink)
    fig.text(.55, .706, "Joint change vs. past spending with one offer", size=10, color=gray)
    for j, label in enumerate(["Same offer", "Personalized"]):
        fig.text(.292 + .135 * j, .608, label, ha="center", size=10, color=gray)
    rows = [("Past spending", first.history_fixed, first.history_personal),
            ("Predicted gain", first.lift_fixed, first.lift_personal)]
    for i, (label, fixed, personal) in enumerate(rows):
        y = .50 - i * .139
        fig.text(.036, y, label, va="center", size=11, weight="bold", color=ink)
        for j, value in enumerate([fixed, personal]):
            x = .292 + j * .135
            fill = ("#f6e6da" if i == 0 else "#d6eeea") if i == j else "#edf2f4"
            fig.add_artist(plt.Rectangle((x - .064, y - .065), .128, .13,
                                         transform=fig.transFigure, color=fill, lw=0))
            fig.text(x, y, f"{value:.3f}", ha="center", va="center", size=15, color=ink)
    fig.text(.035, .225, f"Change  {first.delta:+.3f} USD", color=ink, weight="bold", size=12)
    fig.text(.035, .173, f"95% interval  {first.low:+.3f} to {first.high:+.3f}", color=gray, size=10)
    ax = fig.add_axes([.60, .233, .343, .418], facecolor="none")
    y = range(1, len(gaps) + 1)
    ax.axvline(0, color=ink, lw=1, ls="--")
    for j, dr, ipw in zip(y, gaps.DR, gaps.IPW):
        ax.plot([dr, ipw], [j - .16, j + .16], color="#93a9b4", lw=1.2)
    ax.scatter(gaps.DR, [j - .16 for j in y], s=45, color=teal, edgecolor="white", zorder=3, label="DR")
    ax.scatter(gaps.IPW, [j + .16 for j in y], s=30, color=bronze, marker="D", edgecolor="white", zorder=4, label="IPW")
    ax.set_yticks(y)
    ax.set_ylim(len(gaps) + .55, .45)
    ax.margins(x=.095)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, labelsize=9, colors=gray)
    ax.grid(axis="x", color="#dbe6e8", lw=.7)
    ax.set_axisbelow(True)
    ax.legend(ncol=2, frameon=False, loc="lower right", bbox_to_anchor=(1.09, -.359),
              fontsize=9, labelcolor=ink, handletextpad=.25, columnspacing=1)
    fig.text(.035, .085, f"In split 1, the lists share {first.overlap:,.0f} recipients. Both estimates favor past spending in nine of ten splits.",
             color=ink, size=10)
    fig.text(.035, .035, "Positive values favor ranking by predicted gain and personalizing the offer. The splits reuse customers.",
             color=gray, size=9.5)
    return fig
