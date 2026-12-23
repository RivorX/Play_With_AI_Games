"""Training dashboards. Only measured arena results describe playing strength."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from src.common.logger_helpers import _parse_mcts_elo_by_simulations
from src.evaluation.elo_trend import trailing_elo
from .progress import Log, number, read_log, records, write_progress

INK, MUTED, GRID = "#142d46", "#506781", "#e0e8ef"
BLUE, TEAL, RED, GOLD, VIOLET = "#2261c6", "#008477", "#c64841", "#c37a12", "#7654b5"
PALETTE = (BLUE, TEAL, VIOLET, GOLD, RED)


def _values(rows, key, scale=1):
    return np.array([number(r.get(key)) for r in rows], dtype=float) * scale


def _has(rows, key):
    return any(number(r.get(key)) is not None for r in rows)


def _fmt(value, spec=".1f", unit=""):
    value = number(value)
    return "—" if value is None else format(value, spec).replace(".", ",") + unit


def _last(rows, key):
    return next((r for r in reversed(rows) if number(r.get(key)) is not None), {})


def _recent(rows, key, markers):
    boundary = max(markers, default=-1)
    data = [number(r.get(key)) for r in rows[-3:] if r["iteration"] > boundary]
    data = [v for v in data if v is not None]
    return (f"Średnia z {len(data)} iter.   " + _fmt(mean(data), "+.4f")) if len(data) >= 2 else "Zmiana po treningu"


def _identity(path):
    name = Path(path).stem
    return name.removesuffix("_performance").removesuffix("_data_quality").replace("_", "  ").upper()


class Dashboard:
    """Fixed type and margin sizes regardless of how many panels have observations."""

    def __init__(self, path, rows, resumes, title, caption, stats, count=0, *, sections=None):
        self.x = np.array([r["iteration"] for r in rows])
        self.resumes = [x for x in resumes if self.x[0] <= x < self.x[-1]]
        # A section starts on its own row. An unpaired panel uses the entire width.
        slots, headings = [], []
        top = 228
        for heading, size in sections or [(None, count)]:
            if not size:
                continue
            if heading:
                headings.append((top, heading))
                top += 49
            for i in range(size):
                width = 1444 if i == size - 1 and i % 2 == 0 else 711
                slots.append((28 + (i % 2) * 733, top + (i // 2) * 346, width))
            top += 346 * ((size + 1) // 2)
        self.slots = iter(slots)
        self.w, self.h = 1500, top + 44
        self.fig = Figure(figsize=(self.w / 100, self.h / 100), facecolor="#eff4f8")
        FigureCanvasAgg(self.fig)
        self.rect(0, 0, self.w, 108, INK)
        self.rect(0, 0, 9, 108, "#41ceb6")
        self.text(38, 35, title, 19, "white", bold=True)
        self.text(38, 76, caption, 10.6, "#dceaf6")
        self.text(1460, 34, _identity(path)[:56], 10, "#9ef1e3", right=True, bold=True)
        self.text(1460, 76, f"Iteracja {self.x[-1]}", 11, "white", right=True)
        for index, (y, heading) in enumerate(headings, 1):
            self.text(30, y + 20, f"{index:02d}", 11, TEAL, bold=True)
            self.text(68, y + 20, heading, 12, INK, bold=True)
            self.text(1464, y + 20, "Przebieg  /  według iteracji", 9.5, MUTED, right=True)
        for i, (label, value, note) in enumerate(stats):
            left = 38 + i * 365
            if i:
                self.rect(left - 17, 132, 1, 76, "#cad8e5")
            self.text(left, 137, label.upper(), 9.2, MUTED, bold=True)
            self.text(left, 171, value, 18, INK, bold=True)
            self.text(left, 201, note, 10, MUTED)

    def rect(self, left, top, width, height, color):
        self.fig.add_artist(Rectangle(
            (left / self.w, 1 - (top + height) / self.h), width / self.w, height / self.h,
            transform=self.fig.transFigure, color=color, linewidth=0, zorder=-1,
        ))

    def text(self, x, y, label, size, color, *, bold=False, right=False):
        self.fig.text(x / self.w, 1 - y / self.h, label, fontsize=size, color=color,
                      weight="bold" if bold else "normal", va="center", ha="right" if right else "left")

    def panel(self, title, note, *, timeline=True, start=None):
        left, top, width = next(self.slots)
        self.rect(left, top, width, 326, "white")
        self.text(left + 22, top + 27, title, 13, INK, bold=True)
        self.text(left + 22, top + 54, note, 9.6, MUTED)
        ax = self.fig.add_axes(((left + 78) / self.w, 1 - (top + 285) / self.h,
                                (width - 106) / self.w, 181 / self.h))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=MUTED, labelsize=9, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.margins(y=0.17)
        if timeline:
            lo = self.x[0] if start is None else start
            hi = self.x[-1]
            ax.set_xlim(lo - .65, hi + .65)
            if hi - lo <= 14:
                ax.set_xticks(range(lo, hi + 1))
            else:
                ax.set_xticks(np.linspace(lo, hi, 10).round().astype(int))
            for x in self.resumes:
                ax.axvline(x, linestyle="--", color=RED, lw=1.1, alpha=.7, zorder=1)
        return ax

    def save(self, output, footer):
        self.text(32, self.h - 23, footer, 9.7, MUTED)
        if self.resumes:
            self.text(1464, self.h - 23, "Czerwona linia przerywana = wznowienie", 9.5, RED, right=True)
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.fig.savefig(path, dpi=116)
        finally:
            self.fig.clear()
            self.fig.set_canvas(None)
        return True


def _render_groups(path, rows, resumes, title, caption, stats, groups, output, footer):
    sections = [(name, len(panels)) for name, panels in groups]
    d = Dashboard(path, rows, resumes, title, caption, stats, sections=sections)
    for _, panels in groups:
        for panel in panels:
            panel(d)
    return d.save(output, footer)


def _legend(ax):
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, loc="lower left", bbox_to_anchor=(0, 1.025),
                  ncol=len(labels), fontsize=9.1, handlelength=1.45, handletextpad=.45,
                  borderaxespad=0, columnspacing=1.4, frameon=False, labelcolor=INK)


def _line(ax, x, y, name, color, resumes):
    # A missing point breaks the line. Never interpolate across a restart.
    for i, part in enumerate(np.split(np.arange(len(x)), np.searchsorted(x, sorted(resumes)))):
        ax.plot(x[part], y[part], label=name if i == 0 else None, color=color, lw=2,
                marker="o" if len(x) < 70 else ".", markersize=4.5, zorder=3)


def _lines(d, rows, title, note, series, *, scale=1, zero=False):
    ax = d.panel(title, note)
    for key, name, color in series:
        if _has(rows, key):
            _line(ax, d.x, _values(rows, key, scale), name, color, d.resumes)
    if zero:
        ax.axhline(0, color=MUTED, lw=1)
    _legend(ax)


def _delta(d, rows, key, title, note, se=None):
    ax = d.panel(title, note)
    y = _values(rows, key)
    valid = np.isfinite(y)
    ax.axhline(0, color=MUTED, lw=1)
    colors = np.where(y[valid] >= 0, TEAL, RED)
    bars = ax.bar(d.x[valid], y[valid], color=colors, width=.63, zorder=2)
    errors = _values(rows, se) if se else np.full(len(rows), np.nan)
    measured = valid & np.isfinite(errors) & (errors >= 0)
    if measured.any():
        ax.errorbar(d.x[measured], y[measured], errors[measured], fmt="none",
                    color=INK, capsize=3, lw=1.1, zorder=3)
    if len(rows) <= 10:
        for bar, error in zip(bars, errors[valid]):
            v = bar.get_height()
            sign = 1 if v >= 0 else -1
            pad = error if np.isfinite(error) and error > 0 else 0
            ax.annotate(_fmt(v, "+.4f") if v else "0",
                        (bar.get_x() + bar.get_width() / 2, v + sign * pad),
                        xytext=(0, sign * 6), textcoords="offset points", ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=8.5, color=INK)
        ax.margins(y=.23)
    if np.all(y[valid] == 0) and not measured.any():
        ax.set_yticks([0])


def _arena(d, rows):
    ax = d.panel("Wynik na arenie  ·  % punktów",
                 "50% oznacza równowagę. Kreski pokazują ±1 błąd standardowy, gdy jest dostępny.")
    ax.axhline(50, color=MUTED, lw=1, ls=":")
    for key, se, label, color, marker, offset in (
        ("arena_pct", "arena_se_pp", "MCTS vs best", BLUE, "o", -.12),
        ("nn_pct", "nn_se_pp", "Sieć vs best", VIOLET, "D", .12),
        ("anchor_pct", None, "MCTS vs stały IL", TEAL, "s", 0),
    ):
        y = _values(rows, key)
        valid = np.isfinite(y)
        if not valid.any():
            continue
        x = d.x + offset
        ax.scatter(x[valid], y[valid], s=52, color=color, marker=marker, label=label, zorder=4)
        if se:
            errors = _values(rows, se)
            mask = valid & np.isfinite(errors) & (errors >= 0)
            if mask.any():
                ax.errorbar(x[mask], y[mask], errors[mask], fmt="none", capsize=4, color=color)
    promoted = (_values(rows, "rl_best_model") == 1) & np.isfinite(_values(rows, "arena_pct"))
    if promoted.any():
        ax.scatter(d.x[promoted] - .12, _values(rows, "arena_pct")[promoted],
                   marker="o", facecolors="none", edgecolors=TEAL, lw=2, s=155, label="Promocja", zorder=5)
    _legend(ax)
    lo, hi = ax.get_ylim()
    ax.set_ylim(max(0, min(lo, 45)), min(100, max(hi, 55)))


def _ratings(main):
    series = defaultdict(list)
    for step, row in sorted(main.rows.items()):
        entries = _parse_mcts_elo_by_simulations(row.get("estimated_elo_mcts_by_simulations"))
        for model in ("nn", "mcts"):
            prefix = "estimated_elo_" + model
            budget = number(row.get(prefix + "_simulations")) if model == "mcts" else 0
            if budget is None or budget < 0 or (model == "mcts" and budget < 1):
                continue
            entries.setdefault(int(budget), {
                "elo": row.get(prefix), "se": row.get(prefix + "_se"),
                "ci95": [row.get(prefix + "_ci95_low"), row.get(prefix + "_ci95_high")],
            })
        for budget, entry in entries.items():
            value = number(entry.get("elo"))
            if value is not None and value > 0:
                low, high = map(number, entry.get("ci95", (None, None)))
                series[budget].append((step, value, number(entry.get("se")), low, high))
    return {k: v for k, v in series.items() if len(v) >= 2}


def _elo(d, ratings, title):
    start = min(points[0][0] for points in ratings.values())
    ax = d.panel(title, "Punkty = pomiary z 95% przedziałem, jeśli dostępny. Linia = trend do 5 pomiarów.",
                 start=start)
    for i, (budget, points) in enumerate(sorted(ratings.items())):
        color = PALETTE[i % len(PALETTE)]
        x, y, se, low, high = np.array(points, float).T
        ax.vlines(x, low, high, color=color, alpha=.65)
        ax.scatter(x, y, s=22, color=color, zorder=3)
        for j, part in enumerate(np.split(np.arange(len(x)), np.searchsorted(x, sorted(d.resumes)))):
            if len(part):
                ax.plot(x[part], trailing_elo(y[part], se[part]), lw=2, color=color,
                        label=("MCTS " + str(budget) if budget else "Sieć") if j == 0 else None)
    _legend(ax)


def _transfer(d, rows):
    ax = d.panel("Bilans trafień top‑1  ·  pkt proc.",
                 "Zmiana trafności w każdej grupie. Grupy mają różne liczebności i nie sumują się.")
    ax.axhline(0, color=MUTED, lw=1)
    for key, name, color, offset in (("corrections_pp", "Korekty MCTS", BLUE, -.18),
                                     ("prior_agreement_pp", "Wcześniejsza zgodność", RED, .18)):
        if _has(rows, key):
            ax.bar(d.x + offset, _values(rows, key), width=.34, color=color, label=name)
    y = _values(rows, "all_pp")
    ax.scatter(d.x, y, marker="D", color=INK, s=33, label="Cały zbiór", zorder=4)
    se = _values(rows, "top1_se_pp")
    mask = np.isfinite(se) & (se >= 0) & np.isfinite(y)
    if mask.any():
        ax.errorbar(d.x[mask], y[mask], se[mask], color=INK, capsize=3, fmt="none")
    _legend(ax)


def _corrections(d, rows):
    _lines(d, rows, "Korekty MCTS  ·  zmiana top‑1 w pkt proc.",
           "Wzrost na odłożonych partiach pokazuje, czy korekty się generalizują.",
           [("trained_correction_top1_gain", "Trening", BLUE),
            ("correction_audit_top1_gain", "Odłożone partie", TEAL)], scale=100, zero=True)


def _main_stats(rows):
    last = rows[-1]
    match = _last(rows, "arena_pct")
    arena_label = "Brak pomiaru"
    if match:
        arena_label = f"Iter. {match['iteration']}   /   {_fmt(match['eval_games'], '.0f')} partii"
        if match["arena_se_pp"] is not None:
            arena_label += "   /   SE " + _fmt(match["arena_se_pp"], ".1f", " pp")
    total = _values(rows, "iteration_min")
    played = _values(rows, "played_positions")
    speed = _fmt(last["played_positions_per_sec"], ".1f", " poz./s")
    stats = [
        ("MCTS vs best", _fmt(match.get("arena_pct"), ".1f", "%"), arena_label),
        ("Rozegrane pozycje", _fmt(np.nansum(played) if np.isfinite(played).any() else None, ",.0f").replace(",", " "),
         "Łącznie w self-play   /   teraz " + speed),
        ("Czas wszystkich iteracji", _fmt(np.nansum(total) if np.isfinite(total).any() else None, ".1f", " min"),
         "Ostatnia iteracja   /   " + _fmt(last["iteration_min"], ".1f", " min")),
    ]
    if last["top1_net"] is not None:
        stats.append(("Bilans top‑1 poza treningiem", _fmt(last["top1_net"], "+.0f"),
                      f"Zyskane {last['top1_gained']:.0f}   /   utracone {last['top1_lost']:.0f}"))
    else:
        stats.append(("Strata na treningu", _fmt(last.get("avg_loss"), ".4f"), "Ostatnia iteracja"))
    return stats


def _arena_games(d, rows):
    games = _values(rows, "eval_games")
    valid = (games > 0) & np.isfinite(_values(rows, "arena_pct"))
    results = ("eval_wins", "eval_draws", "eval_losses")
    for key in results:
        valid &= np.isfinite(_values(rows, key))
    last = rows[np.flatnonzero(valid)[-1]]
    w, d_count, losses = (_fmt(last[key], ".0f") for key in results)
    ax = d.panel("Bilans partii MCTS z best",
                 f"Iteracja {last['iteration']}   /   wygrane {w}   /   remisy {d_count}   /   przegrane {losses}")
    base = np.zeros(len(rows))
    for key, name, color in (("eval_wins", "Wygrane", TEAL), ("eval_draws", "Remisy", "#a9bed1"),
                              ("eval_losses", "Przegrane", RED), ("eval_unresolved", "Bez wyniku", GOLD)):
        values = _values(rows, key)
        mask = valid & np.isfinite(values)
        if not mask.any() or (key == "eval_unresolved" and not values[mask].any()):
            continue
        ax.bar(d.x[mask], values[mask], bottom=base[mask], color=color, label=name, width=.72)
        base[mask] += values[mask]
    if valid.sum() <= 12:
        for x, y in zip(d.x[valid], base[valid]):
            ax.annotate(f"{y:.0f}", (x, y), xytext=(0, 5), ha="center",
                        textcoords="offset points", color=INK, fontsize=9)
    _legend(ax)


def _arena_evidence(d, rows):
    last = _last(rows, "arena_promote_e")
    note = (
        f"Iter. {last['iteration']}   /   E za awansem {_fmt(last['arena_promote_e'], '.2f')}"
        f" z {_fmt(last['arena_promote_threshold'], '.2f')}   /   1× oznacza osiągnięcie progu."
    )
    ax = d.panel("Decyzja o awansie  ·  E względem progu", note)
    ax.axhline(1, color=INK, ls="--", lw=1.2)
    for key, label, color, offset in (("promote", "Awans", TEAL, -.2), ("reject", "Odrzucenie", RED, .2)):
        e = _values(rows, f"arena_{key}_e")
        threshold = _values(rows, f"arena_{key}_threshold")
        valid = np.isfinite(e) & np.isfinite(threshold) & (threshold > 0)
        ratio = e[valid] / threshold[valid]
        x = d.x[valid] + offset
        ax.bar(x, np.minimum(ratio, 1.2), width=.38, color=color, label=label, zorder=2)
        for at, value in zip(x[ratio > 1.2], ratio[ratio > 1.2]):
            ax.annotate(_fmt(value, ".2g", "×"), (at, 1.2), xytext=(0, 3),
                        textcoords="offset points", ha="center", color=color, fontsize=8)
    ax.set_ylim(0, 1.45)
    _legend(ax)


def _strength_panels(main, rows):
    latest = rows[-1]
    has_match = _has(rows, "arena_pct")
    if any(_has(rows, k) for k in ("arena_pct", "nn_pct", "anchor_pct")):
        yield lambda d: _arena(d, rows)
    if any(r["arena_pct"] is not None and (r["eval_games"] or 0) > 0
           and all(number(r.get(key)) is not None for key in ("eval_wins", "eval_draws", "eval_losses"))
           for r in rows):
        yield lambda d: _arena_games(d, rows)
    if _has(rows, "arena_promote_e") and _has(rows, "arena_promote_threshold"):
        yield lambda d: _arena_evidence(d, rows)
    ratings = _ratings(main)
    if 0 in ratings:
        nn = {0: ratings.pop(0)}
        yield lambda d: _elo(d, nn, "Elo  ·  sama sieć")
    if ratings:
        yield lambda d: _elo(d, ratings, "Elo  ·  osobny trend dla każdego budżetu MCTS")
    if not has_match or (latest.get("mcts_eval_scheduled") and latest["arena_pct"] is None):
        yield lambda d: _arena_status(d, rows)


def _arena_status(d, rows):
    row = rows[-1]
    status = str(row.get("arena_status") or "").strip().lower()
    stage = str(row.get("eval_stage") or "").strip().lower()
    unavailable = status == "unavailable" or "unavailable" in stage
    scheduled = number(row.get("mcts_eval_scheduled"))
    remaining = number(row.get("mcts_eval_in_iterations"))
    reason = str(row.get("arena_reason") or "").lower()
    failed = unavailable or scheduled == 1
    headline = "Brak wyniku zaplanowanej areny" if failed else "Oczekiwanie na pierwszy mecz"
    if unavailable and ("exhaust" in reason or "fewer than two" in reason):
        headline = "Wyczerpana pula otwarć do awansu"
    best = _fmt(row.get("best_iteration"), ".0f")
    games = _fmt(row.get("eval_games"), ".0f")
    note = f"Iteracja {row['iteration']}   /   best z iteracji {best}"
    if remaining is not None and remaining > 0:
        note += f"   /   następna arena w planie na iterację {row['iteration'] + remaining:.0f}"
    ax = d.panel("MCTS vs best  ·  status areny", note)
    ax.set_axis_off()
    ax.text(0, .76, headline, transform=ax.transAxes, weight="bold", color=RED if failed else BLUE, fontsize=15)
    detail = (f"Liczba partii   {games}     /     Brak podstaw do awansu w tej iteracji."
              if failed else "Po meczu zobaczysz wynik punktowy i bilans wygranych, remisów i porażek.")
    ax.text(0, .45, detail, transform=ax.transAxes, color=INK, fontsize=11)
    ax.text(0, .16, "Próg odniesienia to 50% punktów. Brak wyniku nie oznacza porażki.",
            transform=ax.transAxes, color=MUTED, fontsize=10)


def _generation_panels(rows):
    if _has(rows, "played_positions") or _has(rows, "positions_added"):
        yield lambda d: _lines(
            d, rows, "Od self-play do replayu  ·  tys. pozycji",
            "Różnica obejmuje m.in. limit próbek z partii i pozycje odłożone do oceny.",
            [("played_positions", "Rozegrane", BLUE), ("positions_added", "Dodane do replayu", TEAL)],
            scale=.001)
    if _has(rows, "selfplay_draw_rate"):
        games = _fmt(rows[-1].get("selfplay_completed_games"), ".0f")
        truncated = _fmt(_values(rows[-1:], "selfplay_truncated_rate", 100)[0], ".1f", "%")
        yield lambda d: _lines(
            d, rows, "Wyniki self-play  ·  % ukończonych partii",
            f"Ostatnia iteracja   /   {games} ukończonych partii   /   {truncated} wszystkich gier przerwano.",
            [("selfplay_decisive_rate", "Rozstrzygnięte", BLUE), ("selfplay_draw_rate", "Remisy", VIOLET)],
            scale=100)
    if _has(rows, "mcts_prior_changed_rate"):
        yield lambda d: _lines(
            d, rows, "Jak często MCTS zmienia ruch sieci  ·  %",
            "Wyższe Q oznacza przewagę według wyszukiwania. Wynik partii mierzy arena.",
            [("mcts_prior_changed_rate", "Wszystkie zmiany", BLUE),
             ("mcts_useful_change_rate", "Zmiany z wyższym Q", TEAL)], scale=100)
    if _has(rows, "train_applied_draw_ratio") or _has(rows, "train_replay_passes"):
        yield lambda d: _lines(
            d, rows, "Intensywność uczenia  ·  wielokrotność",
            "Losowania na nową pozycję i liczba zaplanowanych przejść przez główny bufor.",
            [("train_applied_draw_ratio", "Na nową pozycję", BLUE),
             ("train_replay_passes", "Przejścia przez bufor", VIOLET)])


def _losses(d, rows):
    ax = d.panel("Strata  ·  zmiana względem startu w %",
                 "Każda seria ma własny punkt odniesienia. W legendzie ostatnia wartość bez przeliczenia.")
    ax.axhline(0, color=MUTED, lw=1)
    for key, name, color in (("avg_loss", "Łączna", INK), ("policy_loss", "Policy", BLUE),
                             ("value_loss", "Value", GOLD)):
        values = _values(rows, key)
        measured = values[np.isfinite(values)]
        if len(measured) and measured[0] > 0:
            label = name + "  " + _fmt(values[-1], ".3f")
            _line(ax, d.x, 100 * (values / measured[0] - 1), label, color, d.resumes)
    _legend(ax)


def _update_steps(d, rows):
    phases = {"value_warmup": "rozgrzewka value", "value_only": "tylko value",
              "policy_only": "tylko policy", "joint": "policy i value", "no_update": "bez aktualizacji"}
    phase = phases.get(rows[-1].get("training_phase"))
    note = "Wspólny krok liczy się dla obu celów."
    if phase:
        note += "   Ostatnia iteracja  /  " + phase
    ax = d.panel("Kroki optymalizatora  ·  aktywne cele", note)
    series = [("optimizer_steps_planned", "Plan", MUTED), ("optimizer_steps_applied", "Wykonane", VIOLET),
              ("policy_update_steps", "Policy", BLUE), ("value_update_steps", "Value", TEAL)]
    for i, (key, label, color) in enumerate(series):
        y = _values(rows, key)
        mask = np.isfinite(y)
        if mask.any():
            x = d.x + (i - 1.5) * .2
            ax.bar(x[mask], y[mask], width=.18, color=color, label=label)
            ax.scatter(x[y == 0], y[y == 0], marker="_", color=color, s=35, zorder=3)
    ax.set_ylim(bottom=0, top=max(1, ax.get_ylim()[1]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    _legend(ax)


def _training_panels(rows):
    if any((number(row.get(k)) or 0) > 0 for row in rows for k in ("avg_loss", "policy_loss", "value_loss")):
        yield lambda d: _losses(d, rows)
    if _has(rows, "policy_top1_acc") or _has(rows, "value_wdl_acc"):
        yield lambda d: _lines(
            d, rows, "Trafność na treningu  ·  %",
            "Policy mierzy zgodność ruchu z celem MCTS. WDL mierzy trafienie wyniku partii.",
            [("policy_top1_acc", "Policy top‑1", BLUE), ("policy_top3_acc", "Policy top‑3", TEAL),
             ("value_wdl_acc", "WDL", GOLD)], scale=100)
    if _has(rows, "learning_rate"):
        lr = _fmt(rows[-1].get("learning_rate"), ".3g")
        yield lambda d: _lines(
            d, rows, "Tempo uczenia  ·  LR × 10⁶",
            f"Ostatni learning rate   /   {lr}. Na osi 25 oznacza 0,000025.",
            [("learning_rate", "LR", VIOLET)], scale=1e6)
    if _has(rows, "optimizer_steps_applied"):
        yield lambda d: _update_steps(d, rows)
    if _has(rows, "grad_total_norm"):
        clip = _fmt(_values(rows[-1:], "grad_clip_fraction", 100)[0], ".2f", "%")
        skipped = _fmt(rows[-1]["grad_skipped_steps"], ".0f")
        yield lambda d: _lines(
            d, rows, "Stabilność gradientu  ·  norma przed przycięciem",
            f"Ostatnia iteracja   /   clipping w {clip} kroków   /   pominięto {skipped}.",
            [("grad_total_norm", "Średnia", BLUE), ("grad_total_norm_max", "Maksimum", GOLD)])
    if any((r["grad_skipped_steps"] or 0) > 0 or (number(r.get("grad_no_active_objective_steps")) or 0) > 0
           for r in rows):
        yield lambda d: _lines(
            d, rows, "Kroki bez aktualizacji sieci", "Liczba kroków optymalizatora w każdej iteracji.",
            [("grad_skipped_steps", "Pominięte", RED), ("grad_no_active_objective_steps", "Bez aktywnego celu", GOLD)])


def _generalization_panels(rows, resumes):
    if _has(rows, "correction_audit_top1_gain") or _has(rows, "trained_correction_top1_gain"):
        yield lambda d: _corrections(d, rows)
    if _has(rows, "all_pp"):
        yield lambda d: _transfer(d, rows)
    if _has(rows, "holdout_policy_kl_reduction"):
        kl_note = "Powyżej zera lepsza zgodność z MCTS."
        if _has(rows, "holdout_policy_kl_reduction_se"):
            kl_note += " Kreski ±1 SE."
        kl_note += "   " + _recent(rows, "holdout_policy_kl_reduction", resumes)
        yield lambda d: _delta(d, rows, "holdout_policy_kl_reduction", "Policy  ·  spadek KL względem MCTS",
                               kl_note, "holdout_policy_kl_reduction_se")
    if _has(rows, "holdout_value_brier_reduction"):
        calibration = _last(rows, "holdout_calibration_brier_reduction")
        note = "Powyżej zera lepsza prognoza WDL."
        if calibration:
            change = _fmt(calibration["holdout_calibration_brier_reduction"], "+.4f")
            note += f"   W tym kalibracja IL w iter. {calibration['iteration']}   {change}."
        else:
            note += "   " + _recent(rows, "holdout_value_brier_reduction", resumes)
        if _has(rows, "brier_se"):
            note += " Kreski ±1 SE."
        yield lambda d: _delta(d, rows, "holdout_value_brier_reduction",
                               "Value  ·  łączny spadek błędu Brier", note, "brier_se")
    if _has(rows, "holdout_optimizer_brier_reduction") and (
        _has(rows, "holdout_calibration_brier_reduction") or not _has(rows, "holdout_value_brier_reduction")
    ):
        optimizer_note = "Po wyłączeniu efektu kalibracji IL. Powyżej zera lepiej."
        if _has(rows, "holdout_optimizer_brier_se"):
            optimizer_note += " Kreski ±1 SE."
        yield lambda d: _delta(d, rows, "holdout_optimizer_brier_reduction",
                               "Value  ·  spadek błędu Brier dzięki treningowi", optimizer_note,
                               "holdout_optimizer_brier_se")
    if _has(rows, "holdout_top3_gain_pp"):
        yield lambda d: _lines(
            d, rows, "Ruch MCTS w rankingu sieci  ·  zmiana w pkt proc.",
            "Jak często ruch wskazany przez MCTS trafia na pierwsze miejsce lub do pierwszej trójki.",
            [("holdout_top1_gain_pp", "Top‑1", BLUE), ("holdout_top3_gain_pp", "Top‑3", TEAL)], zero=True)
    if _has(rows, "holdout_mrr_gain"):
        yield lambda d: _delta(
            d, rows, "holdout_mrr_gain", "Zmiana średniej odwrotności miejsca  ·  MRR",
            "Wzrost oznacza awans ruchów MCTS w rankingu. Miejsca 1, 2 i 3 dają 1, ½ i ⅓ punktu.")


def render_rl_main(main_csv_path, data_quality_csv_path, performance_csv_path, output_path,
                   run_context_lines=None, *, progress_csv_path=None):
    main = read_log(main_csv_path)
    rows = list(records(main, read_log(data_quality_csv_path), read_log(performance_csv_path), primary=main))
    if not rows:
        return False
    if progress_csv_path is not None:
        write_progress(progress_csv_path, rows)
    last = rows[-1]
    caption = ["Best z iter. " + _fmt(last["best_iteration"], ".0f")]
    if last.get("selfplay_actor"):
        caption.append("Aktor self-play   " + last["selfplay_actor"])
    match = _last(rows, "arena_pct")
    if match:
        budget = match["arena_avg_simulations"]
        arena = "Ostatnia arena" + (f" MCTS {budget:.0f}" if budget else "")
        reference = number(match.get("best_iteration_before"))
        if reference is not None:
            arena += f" vs best {reference:.0f}"
        if number(match.get("rl_best_model")) == 1:
            arena += " z promocją"
        elif match.get("promotion_status"):
            arena += " bez promocji"
        caption.append(arena)
    else:
        caption.append("Brak wyniku areny do oceny siły gry")
    remaining = number(last.get("mcts_eval_in_iterations"))
    if remaining is not None:
        caption.append(f"Plan areny  /  iter. {last['iteration'] + remaining:.0f}")
    if last["top1_regression_warning"]:
        caption.append("Spadek top‑1 przekracza 2 SE")
    if last.get("grad_skipped_steps"):
        caption.append(_fmt(last["grad_skipped_steps"], ".0f", " pominiętych kroków"))
    size = _fmt(last.get("holdout_rows"), ".0f")
    groups = [
        ("Siła gry i awanse modelu", list(_strength_panels(main, rows))),
        ("Self-play, wyszukiwanie i dopływ próbek", list(_generation_panels(rows))),
        ("Uczenie sieci i stabilność optymalizatora", list(_training_panels(rows))),
        (f"Generalizacja   /   ostatnia próba obejmuje {size} odłożonych pozycji",
         list(_generalization_panels(rows, main.resumes))),
    ]
    footer = "Zmiany na odłożonych partiach mierzymy przed i po treningu na tych samych pozycjach w obrębie iteracji."
    budget = number(main.config.get("mcts_simulations"))
    if budget:
        footer += f"  Cel self-play = {budget:.0f} symulacji na ruch."
    elif run_context_lines:
        footer += "  " + str(run_context_lines[-1])[:46]
    return _render_groups(main_csv_path, rows, main.resumes, "RL   /   Przebieg treningu",
                          "     •     ".join(caption), _main_stats(rows), groups, output_path, footer)


def _age(d, rows):
    ax = d.panel("Wiek próbek  ·  % losowań",
                 "Wiek liczymy od wygenerowania pozycji. Odświeżenie celu nie resetuje wieku.")
    fresh = _values(rows, "sample_age_new_fraction", 100)
    recent = _values(rows, "sample_age_le1_fraction", 100)
    ax.bar(d.x, fresh, color=TEAL, label="Bieżąca iteracja")
    ax.bar(d.x, recent - fresh, bottom=fresh, color=BLUE, label="Poprzednia")
    ax.bar(d.x, 100 - recent, bottom=recent, color="#a7bcd1", label="Starsze")
    ax.set_ylim(0, 100)
    _legend(ax)


def _version_mix(last):
    groups = defaultdict(lambda: np.zeros(2))
    versions = last.get("versions")
    if not isinstance(versions, list):
        return {}
    for entry in versions:
        if not isinstance(entry, dict):
            continue
        teacher = number(entry.get("teacher"))
        key = "?" if teacher is None or teacher < 0 else f"v{teacher:.0f}"
        if entry.get("buffer") == "champion":
            key = "best " + key
        groups[key] += [number(entry.get(k)) or 0 for k in ("applied_draws", "policy_mass")]
    if not groups or min(sum(groups.values())) <= 0:
        return {}
    order = sorted(groups, key=lambda key: groups[key][0], reverse=True)
    if len(order) > 7:
        groups["inne"] = sum(groups.pop(key) for key in order[6:])
        order = order[:6] + ["inne"]
    total = sum(groups.values())
    return {key: 100 * groups[key] / total for key in order}


def _versions(d, mix):
    ax = d.panel("Wersje nauczyciela  ·  ostatnia iteracja",
                 "Udział w losowaniach i w sumie wag policy po ważeniu próbek, w %.", timeline=False)
    x = np.arange(len(mix))
    draws, mass = np.array(list(mix.values())).T
    ax.bar(x - .19, draws, color=BLUE, width=.37, label="Losowania")
    ax.bar(x + .19, mass, color=TEAL, width=.37, label="Waga policy")
    ax.set_xticks(x, list(mix))
    _legend(ax)


def _refresh(d, rows, note=None):
    last = rows[-1]
    updated = _fmt(last.get("reanalyse_updated"), ".0f")
    used = _fmt(last.get("reanalyse_trained"), ".0f")
    _lines(d, rows, "Ponowna analiza MCTS  ·  pozycje",
           str(note)[:82] if note else f"Ostatnia iteracja   /   zmienione cele {updated}   /   użyte w treningu {used}",
           [("reanalyse_selected", "Wybrane", MUTED), ("reanalyse_updated", "Zmienione", BLUE),
            ("reanalyse_trained", "Użyte w treningu", TEAL)])


def _add_lines(panels, rows, title, note, series, *, scale=1, zero=False):
    """Keep constant references beside changing curves, skip flat or missing panels."""
    selected, previous = [], []
    changing = False
    for item in series:
        values = _values(rows, item[0])
        measured = values[np.isfinite(values)]
        if not measured.size or not measured.any():
            continue
        if any(np.array_equal(values, other, equal_nan=True) for other in previous):
            continue
        changing |= len(measured) == 1 or np.ptp(measured) > 1e-9
        selected.append(item)
        previous.append(values)
    if changing:
        panels.append(lambda d: _lines(d, rows, title, note, selected, scale=scale, zero=zero))


def _quality_groups(rows, reanalysis_context):
    replay, search, training = [], [], []
    if _has(rows, "sample_age_new_fraction") and _has(rows, "sample_age_le1_fraction"):
        replay.append(lambda d: _age(d, rows))
    _add_lines(replay, rows, "Rozmiar bufora  ·  tys. pozycji",
               "Wielkość głównego replayu i zapas pozycji przechowywanych dla modelu best.",
               [("replay_size", "Replay", BLUE), ("replay_capacity", "Pojemność", MUTED),
                ("champion_replay_size", "Bufor best", TEAL)], scale=.001)
    _add_lines(replay, rows, "Selekcja i wymiana  ·  tys. pozycji",
               "Limit działa przy selekcji. Nadpisanie i zmiana pojemności dotyczą starych próbek.",
               [("replay_cap_dropped_positions", "Limit partii", GOLD),
                ("replay_overwritten_positions", "Nadpisane", RED),
                ("replay_resize_dropped_positions", "Zmiana pojemności", VIOLET)], scale=.001)
    _add_lines(replay, rows, "Co zatrzymuje limit próbek  ·  średnie KL",
               "Większe KL oznacza większą różnicę między celem MCTS a rozkładem aktora.",
               [("selfplay_teacher_cap_selected_policy_kld_mean", "Zachowane", TEAL),
                ("selfplay_teacher_cap_dropped_policy_kld_mean", "Odrzucone", RED)])
    _add_lines(replay, rows, "Źródło pozycji w replayu  ·  %",
               "Spadek udziału learnera pokazuje, kiedy zaczyna dominować starsza sieć.",
               [("replay_source_learner_fraction", "Learner", BLUE),
                ("replay_source_frozen_best_fraction", "Best", TEAL),
                ("replay_source_frozen_history_fraction", "Historia", VIOLET)], scale=100)
    mix = _version_mix(rows[-1])
    if mix:
        replay.append(lambda d: _versions(d, mix))

    _add_lines(search, rows, "Rozkład budżetu  ·  symulacje na pozycję",
               "P10 i P90 wyznaczają środkowe 80% przydziałów. Cel dotyczy średniego budżetu.",
               [("mcts_budget_target", "Cel", MUTED), ("mcts_budget_p10", "P10", GOLD),
                ("mcts_budget_p50", "Mediana", BLUE), ("mcts_budget_p90", "P90", TEAL)])
    _add_lines(search, rows, "Realizacja budżetu  ·  symulacje na pozycję",
               "Porównanie średniego przydziału i wykonanej pracy w self-play.",
               [("mcts_avg_budget", "Przydzielone", BLUE), ("mcts_fresh_sims", "Nowe", TEAL),
                ("mcts_avg_sims", "Z odziedziczonymi", VIOLET)])
    _add_lines(search, rows, "Zmiany ruchu w fazach gry  ·  %",
               "Odsetek pozycji, w których ruch MCTS różni się od pierwszego wyboru sieci.",
               [("mcts_changed_opening_rate", "Debiut", BLUE),
                ("mcts_changed_middlegame_rate", "Gra środkowa", TEAL),
                ("mcts_changed_endgame_rate", "Końcówka", VIOLET)], scale=100)
    _add_lines(search, rows, "Przewaga Q po zmianie ruchu",
               "Różnica ocen wyszukiwania dla ruchu MCTS i pierwotnego wyboru sieci.",
               [("mcts_changed_q_delta_p10", "P10", GOLD), ("mcts_changed_q_delta_mean", "Średnia", BLUE),
                ("mcts_changed_q_delta_p90", "P90", TEAL)])
    _add_lines(search, rows, "Rozkład celu policy  ·  % masy",
               "Jak duża część prawdopodobieństwa przypada na najlepszy ruch i pierwsze trzy.",
               [("policy_target_top1_prob_mean", "Top‑1", BLUE),
                ("policy_target_top3_prob_mean", "Top‑3", TEAL)], scale=100)
    budgets = [("below_nominal", "Poniżej celu", BLUE), ("nominal_to_4_3", "Cel do 4/3", TEAL),
               ("at_least_4_3", "Od 4/3 celu", VIOLET)]
    if any(_has(rows, "gain_" + group) for group, _, _ in budgets):
        labels = [("gain_" + group, label + "  n=" + _fmt(rows[-1].get("count_" + group), ".0f"), color)
                  for group, label, color in budgets]
        search.append(lambda d: _lines(
            d, rows, "Nauka korekt według budżetu  ·  pkt proc.",
            "Zmiana top‑1 na odłożonych korektach. Liczebności dotyczą ostatniej iteracji.",
            labels, zero=True))

    _add_lines(training, rows, "Wagi próbek policy",
               "P10 pokazuje wagę słabiej ocenianych próbek. Waga 1 odpowiada pełnej sile celu.",
               [("policy_weight_mean", "Średnia", BLUE), ("policy_weight_p10", "P10", GOLD)])
    _add_lines(training, rows, "Wpływ korekt na trening policy  ·  %",
               "Porównanie odsetka próbek z korektą i ich udziału w sumie wag policy.",
               [("policy_correction_fraction", "Próbki", BLUE),
                ("policy_correction_weight_share", "Suma wag", TEAL)], scale=100)
    _add_lines(training, rows, "Zmiana policy od self-play  ·  pkt proc.",
               "Średnia bezwzględna zmiana prawdopodobieństwa ruchu względem aktora.",
               [("policy_drift_pp", "Wszystkie zmierzone", BLUE),
                ("older_policy_drift_pp", "Starsze wersje", VIOLET)])
    _add_lines(training, rows, "Pamięć korekt  ·  liczba trafień top‑1",
               "Ponowny pomiar na korektach z poprzedniej iteracji po kolejnym treningu.",
               [("correction_audit_retention_top1_gained", "Zyskane", TEAL),
                ("correction_audit_retention_top1_lost", "Utracone", RED)])
    wdl_bias = [(f"holdout_{outcome}_bias_after", label, color)
                for outcome, label, color in (("win", "Wygrana", BLUE), ("draw", "Remis", VIOLET),
                                               ("loss", "Przegrana", GOLD))]
    if any(_has(rows, key) for key, _, _ in wdl_bias):
        training.append(lambda d: _lines(
            d, rows, "Kalibracja WDL po treningu  ·  pkt proc.",
            "Powyżej zera sieć zawyża prawdopodobieństwo wyniku na odłożonych pozycjach.",
            wdl_bias, scale=100, zero=True))
    if _has(rows, "fresh_corrections_drawn_pct"):
        training.append(lambda d: _lines(
            d, rows, "Świeże dane w treningu  ·  %",
            "Ile dostępnych korekt wylosowano i jaką część wszystkich losowań stanowiły nowe pozycje.",
            [("fresh_corrections_drawn_pct", "Wykorzystane korekty", TEAL),
             ("fresh_applied_pct", "Udział nowych pozycji", BLUE)]))
    _add_lines(training, rows, "Trudne pozycje startowe  ·  liczba partii",
               "Porównanie planu z faktycznym użyciem archiwum pozycji.",
               [("search_control_requested_starts", "Plan", MUTED),
                ("search_control_selected_starts", "Wybrane", BLUE),
                ("search_control_replayed", "Rozegrane", TEAL)])
    if any((number(r.get("reanalyse_selected")) or 0) > 0 for r in rows):
        training.append(lambda d: _refresh(d, rows, reanalysis_context))
    return [
        ("Skład replayu i selekcja pozycji", replay),
        ("Wyszukiwanie i jakość celów MCTS", search),
        ("Ważenie, pamięć korekt i odświeżanie danych", training),
    ]


def render_rl_data_quality(main_csv_path, data_quality_csv_path, output_path, *, reanalysis_context=None):
    main, quality = read_log(main_csv_path), read_log(data_quality_csv_path)
    rows = list(records(main, quality, Log(), primary=quality))
    if not rows:
        return False
    groups = _quality_groups(rows, reanalysis_context)
    last = rows[-1]
    stats = [
        ("Nowe pozycje", _fmt(last.get("positions_added"), ".0f"), "Po selekcji do replayu"),
        ("Świeże próbki", _fmt(last["fresh_applied_pct"], ".1f", "%"), "Udział w treningu"),
        ("Korekty MCTS", _fmt(last.get("corrections_net"), "+.0f"), "Bilans trafień na korektach"),
        ("Wcześniejsza zgodność", _fmt(last.get("prior_agreement_net"), "+.0f"), "Bilans przy zgodności aktora z MCTS"),
    ]
    return _render_groups(
        data_quality_csv_path, rows, main.resumes, "RL   /   Jakość danych i pamięć sieci",
        "Wskaźniki dotyczą ostatniej iteracji. Bilans to liczba zyskanych trafień pomniejszona o utracone.",
        stats, groups, output_path, "Top‑1 oznacza zgodność najlepszego ruchu sieci z celem MCTS.")


def render_rl_reanalysis_activity(data_quality_csv_path, output_path, *, historical_note=None):
    quality = read_log(data_quality_csv_path)
    rows = list(records(Log(), quality, Log(), primary=quality))
    if not rows or not _has(rows, "reanalyse_selected"):
        return False
    stats = [(label, _fmt(rows[-1].get(key), ".0f"), "Pozycje") for key, label in (
        ("reanalyse_selected", "Wybrane"), ("reanalyse_updated", "Zmienione"),
        ("reanalyse_trained", "Użyte"), ("reanalyse_skipped", "Pominięte"))]
    d = Dashboard(data_quality_csv_path, rows, quality.resumes, "RL   /   Odświeżanie celów MCTS",
                  "Od wyboru pozycji do kroku optymalizatora.", stats, 1)
    _refresh(d, rows, historical_note)
    return d.save(output_path, "Oś X = iteracja. Każda użyta pozycja jest liczona tylko raz w iteracji.")


_EVALUATION_STAGES = ("stage_regular_eval_time_s", "stage_promotion_eval_time_s",
                      "stage_promotion_confirmation_time_s", "stage_elo_eval_time_s")


def _times(rows):
    total = _values(rows, "iteration_total_time_s", 1 / 60)
    play = _values(rows, "stage_selfplay_time_s", 1 / 60)
    train = _values(rows, "stage_train_time_s", 1 / 60)
    evaluation = np.nansum([_values(rows, key, 1 / 60) for key in _EVALUATION_STAGES], axis=0)
    return total, play, train, evaluation


def _duration(d, times):
    total, play, train, evaluation = times
    ax = d.panel("Czas iteracji  ·  minuty", "Koszt ewaluacji widać tylko w iteracjach, w których grano mecze.")
    base = np.zeros(len(total))
    for values, label, color in ((play, "Self-play", BLUE), (train, "Trening", TEAL),
                                 (evaluation, "Ewaluacja", GOLD),
                                 (np.maximum(0, total - np.nan_to_num(play) - np.nan_to_num(train) - evaluation), "Inne", "#a7bcd1")):
        if np.any(values > 0):
            ax.bar(d.x, values, bottom=base, label=label, color=color, width=.74)
            base += np.nan_to_num(values)
    _legend(ax)


def _performance_groups(rows, times):
    stages, inference, mcts = [], [], []
    if np.isfinite(times[0]).any():
        stages.append(lambda d: _duration(d, times))
    _add_lines(stages, rows, "Self-play  ·  pozycje/s",
               "Obie szybkości dotyczą wyłącznie czasu generowania partii.",
               [("played_positions_per_sec", "Rozegrane", BLUE), ("replay_positions_per_sec", "Do replayu", TEAL)])
    _add_lines(stages, rows, "Trening sieci  ·  próbki/s",
               "Przepustowość podczas aktualizacji sieci. Zakres aktywnych głowic może się zmieniać.",
               [("train_samples_per_sec", "Próbki treningowe", TEAL)])
    _add_lines(stages, rows, "Końcówka self-play  ·  sekundy",
               "Czas od ukończenia 90% partii i różnica między pierwszym a ostatnim pracownikiem.",
               [("selfplay_tail_10pct_time_s", "Ostatnie 10% partii", BLUE),
                ("selfplay_worker_finish_spread_s", "Rozrzut zakończeń", GOLD)])

    _add_lines(inference, rows, "Rozmiar batcha  ·  pozycje",
               "Ile pozycji wysyła MCTS i ile serwer łączy w jednym wywołaniu sieci.",
               [("mcts_avg_batch_size", "Żądanie MCTS", BLUE), ("mcts_central_avg_batch_size", "Serwer", TEAL),
                ("central_batch_target_avg", "Cel", MUTED)])
    _add_lines(inference, rows, "Wypełnienie batcha i oczekiwanie MCTS  ·  %",
               "Wypełnienie odnosi się do limitu paczki. Oczekiwanie to część czasu wyszukiwania.",
               [("fill_pct", "Wypełnienie batcha", TEAL), ("mcts_worker_nn_wait_share_pct", "Czekanie na sieć", VIOLET)])
    _add_lines(inference, rows, "Opóźnienie inferencji  ·  ms na żądanie",
               "Czas widziany przez pracownika obejmuje też komunikację i czekanie na serwer.",
               [("central_remote_wait_ms_per_request", "U pracownika", BLUE),
                ("central_server_total_ms_per_request", "Na serwerze", TEAL),
                ("central_worker_ipc_ms_per_request", "Komunikacja", GOLD)])
    _add_lines(inference, rows, "Kolejka i obliczenia  ·  ms na żądanie",
               "Osobne pomiary etapów. Oczekiwanie w kolejce obejmuje zbieranie batcha.",
               [("central_server_queue_wait_ms_per_request", "Kolejka", GOLD),
                ("central_batch_coalesce_wait_ms_per_request", "Zbieranie", VIOLET),
                ("central_server_forward_ms_per_request", "Forward", BLUE),
                ("central_server_output_finalize_wait_ms_per_request", "Finalizacja", TEAL)])
    _add_lines(inference, rows, "Transfer danych  ·  ms na żądanie",
               "Czas przekazywania wejść i odbierania wyników raportowany przez serwer.",
               [("central_server_h2d_ms_per_request", "CPU → GPU", BLUE),
                ("central_server_d2h_ms_per_request", "GPU → CPU", TEAL)])
    _add_lines(inference, rows, "Koszt jednej pozycji  ·  mikrosekundy",
               "Czas na pozycję pozwala uwzględnić różnice w wielkości batcha.",
               [("mcts_worker_nn_wait_ms_per_position", "Czekanie MCTS", VIOLET),
                ("central_server_queue_wait_ms_per_position", "Kolejka", GOLD),
                ("central_server_forward_ms_per_position", "Forward", BLUE)], scale=1000)

    _add_lines(mcts, rows, "Szybkość MCTS  ·  tys. operacji/s",
               "Symulacje i oceny sieci w czasie self-play. Identyczne serie pokazano tylko raz.",
               [("mcts_simulations_per_sec", "Symulacje", BLUE),
                ("mcts_effective_simulations_per_sec", "Efektywne", TEAL),
                ("mcts_nn_evaluations_per_sec", "Oceny sieci", VIOLET)], scale=.001)
    _add_lines(mcts, rows, "Praca na drzewie  ·  sekundy",
               "Suma czasu pracowników. Równoległe wyszukiwania mogą trwać dłużej niż iteracja.",
               [("mcts_search_selection_time_s", "Wybór", BLUE),
                ("mcts_search_backprop_time_s", "Propagacja", TEAL),
                ("mcts_search_root_setup_time_s", "Korzeń", GOLD)])
    _add_lines(mcts, rows, "Przygotowanie wejścia  ·  sekundy",
               "Suma czasu pracowników na przygotowanie danych do inferencji.",
               [("mcts_board_to_tensor_time_s", "Plansza → tensor", BLUE),
                ("mcts_batch_expand_history_time_s", "Historia", VIOLET),
                ("mcts_batch_expand_legal_moves_time_s", "Legalne ruchy", TEAL),
                ("mcts_batch_expand_input_pack_time_s", "Pakowanie", GOLD)])
    _add_lines(mcts, rows, "Obciążenie pracowników  ·  partie",
               "Rozkład liczby partii na pracownika w danej iteracji self-play.",
               [("selfplay_games_per_worker_min", "Minimum", GOLD),
                ("selfplay_games_per_worker_mean", "Średnia", BLUE),
                ("selfplay_games_per_worker_max", "Maksimum", TEAL)])
    return [
        ("Czas iteracji i przepustowość", stages),
        ("Inferencja, kolejka i transfery", inference),
        ("Wyszukiwanie i rozkład pracy", mcts),
    ]


def render_rl_performance(performance_csv_path, output_path, data_quality_csv_path=None,
                          main_csv_path=None):
    main, perf = read_log(main_csv_path), read_log(performance_csv_path)
    rows = list(records(main, Log(), perf, primary=perf))
    if not rows:
        return False
    times = _times(rows)
    total, play, train, evaluation = times
    elapsed = np.nansum(total)
    last = rows[-1]
    stats = [("Czas treningu RL", _fmt(elapsed if np.isfinite(total).any() else None, ".1f", " min"),
              f"Suma z {np.isfinite(total).sum()} iteracji")]
    for label, series in (("Self-play", play), ("Trening sieci", train), ("Ewaluacja", evaluation)):
        valid = np.isfinite(total) & np.isfinite(series)
        if label == "Ewaluacja" and not any(_has(rows, key) for key in _EVALUATION_STAGES):
            valid[:] = False
        duration = series[valid].sum()
        denominator = total[valid].sum()
        stats.append((label, _fmt(100 * duration / denominator if denominator else None, ".1f", "%"),
                      _fmt(duration if denominator else None, ".1f", " min  /  łącznie")))
    for row in rows:
        fill = number(row.get("central_gpu_batch_fill"))
        if fill is not None:
            row["fill_pct"] = 100 * fill
    caption = "     •     ".join((
        "Ostatnia iteracja", _fmt(last["iteration_min"], ".1f", " min"),
        _fmt(last["played_positions_per_sec"], ".1f", " pozycji/s w self-play"),
        _fmt(last["train_samples_per_sec"], ".0f", " próbek/s w treningu"),
    ))
    return _render_groups(
        performance_csv_path, rows, main.resumes, "RL   /   Koszt i wydajność", caption,
        stats, _performance_groups(rows, times), output_path,
        "Przerwy między uruchomieniami nie wchodzą do sumy. Wypełnienie batcha nie mierzy wykorzystania GPU.")
