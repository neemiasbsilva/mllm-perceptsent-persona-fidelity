from __future__ import annotations

import json
import logging
from itertools import cycle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import MaxNLocator

from perceptsent.corpus import model_order
from perceptsent.data import ROOT, SENTIMENT_ORDER
from perceptsent.fidelity import NO_PERSONA, PER_IMAGE, POOLED, RATER
from perceptsent.groups import BR, NON_BR
from perceptsent.population import ANNOTATORS, BOTH, MATCHED, MEASURES, OTHER_GROUP, SWAPPED
from perceptsent.tags import LEVELS
from perceptsent.texts import BOTH_ENGLISH, EVERY_IMAGE, TAGS

FIGURES = ROOT / "figures"
ANALYSIS = ROOT / "outputs" / "analysis"

logging.getLogger("fontTools").setLevel(logging.ERROR)

BLUE = "#7fb0e0"
ORANGE = "#f2a07b"
GREEN = "#7ccaa3"
PURPLE = "#ab9ee0"
TEAL = "#80c4cf"
AMBER = "#efc777"
ROSE = "#e89dbc"
FILL = "#e7e5e0"
INK = "#2b2b2a"
INK_MUTED = "#6f6e69"
PAPER = "#ffffff"
LINE = 72.27 / 25.4 * 0.75
WIDTH = 5.5
COLUMN = 3.35
RULE = "#c9c8c4"
FRAME = "#a3a29e"
FRAME_PAD = 4.0
FRAME_CORNER = 3.0

GROUP_COLORS = {BR: GREEN, NON_BR: BLUE}
GROUP_NAMES = {BR: "BR annotators", NON_BR: "Non-BR annotators"}
RUN_MODELS = {"qwen3-vl-8b_ollama": "Qwen3-VL-8B", "gemma-4-E4B_transformers": "Gemma-4-E4B"}
RUN_STUDIES = {
    "qwen3-vl-8b_ollama": "da Silva et al., 2026a",
    "gemma-4-E4B_transformers": "da Silva et al., 2026b",
}
RUN_NAMES = {run: f"{RUN_MODELS[run]} ({study})" for run, study in RUN_STUDIES.items()}
RUN_COLORS = {"qwen3-vl-8b_ollama": ORANGE, "gemma-4-E4B_transformers": PURPLE}
EARLIER_RUNS = tuple(RUN_NAMES)
EARLIER_TITLE = "Earlier annotations"
NEW_TITLE = "New annotations"
SCENES = "urban scenes"
MODEL_COLORS = ("#0072b2", "#d55e00", "#009e73", "#cc79a7")
EXTRA_COLORS = (*MODEL_COLORS, TEAL, AMBER, ROSE)
MARKERS = "osD^v"
LEGEND_SIZE = 7.0
MARKER_SIZES = {"o": 2.9, "s": 2.7, "D": 2.5, "^": 3.1, "v": 3.1}
LIKERT_COLORS = {
    "Negative": "#c0362c",
    "SlightlyNegative": "#ee9a8a",
    "Neutral": "#e8e8e8",
    "SlightlyPositive": "#8db6de",
    "Positive": "#1f4e8c",
}
LIKERT_TEXT = {
    "Negative": "#ffffff",
    "SlightlyNegative": "#222222",
    "Neutral": "#222222",
    "SlightlyPositive": "#222222",
    "Positive": "#ffffff",
}
VARIANCE_COLORS = {
    "image": "#dfe0b8",
    "within_cell": "#9b5479",
    "interaction": "#a6ad3c",
    "profile": "#4f5e10",
    "within_image": "#55534f",
}
VARIANCE_TEXT = {"image": INK, "within_cell": PAPER, "interaction": INK, "profile": PAPER,
                 "within_image": PAPER}
LABEL_NAMES = {
    "Negative": "Negative",
    "SlightlyNegative": "Slightly negative",
    "Neutral": "Neutral",
    "SlightlyPositive": "Slightly positive",
    "Positive": "Positive",
}
LEVEL_NAMES = {
    "raw": "Raw",
    "lexical": "Lexical",
    "category": "Category",
    "form": "Form",
    "form_rollup": "Form,\nrolled up",
}
CONDITION_COLORS = {"BR persona": GREEN, "counterpart": BLUE, "no persona": INK_MUTED}
CONDITION_MARKERS = {"BR persona": "o", "counterpart": "s", "no persona": "D"}
MODEL_NAMES = {
    "Qwen/Qwen3-VL-8B-Instruct": "Qwen3-VL-8B",
    "Qwen/Qwen3-VL-8B-Thinking": "Qwen3-VL-8B-Thinking",
    "google/gemma-4-E4B-it": "Gemma-4-E4B",
    "google/gemma-4-31B-it": "Gemma-4-31B",
    "Qwen/Qwen3.8-27B": "Qwen3.8-27B",
    "Qwen/Qwen3.6-27B": "Qwen3.6-27B",
}
MEASURE_NAMES = {"sentiment": "Sentiment", "perceptions": "Perceptions"}
SCORE_NAMES = {"accuracy": "Accuracy", "adaptability": "Adaptability", "structure": "Structure",
               "pfs": "PFS"}
SCORE_UNITS = {"accuracy": "1 − mean nEMD", "adaptability": "min(A, 1/A)",
               "structure": "Rank correlation", "pfs": "Geometric mean"}
POPULATION_COLORS = {MATCHED: TEAL, SWAPPED: ROSE, NO_PERSONA: INK_MUTED}
POPULATION_MARKERS = {MATCHED: "o", SWAPPED: "s", NO_PERSONA: "D"}
POPULATION_NAMES = {MATCHED: "The two personas", SWAPPED: "The two personas, swapped",
                    NO_PERSONA: "No persona"}
PAIR_COLORS = {("BR persona", "counterpart"): PURPLE, ("BR persona", "no persona"): GREEN,
               ("counterpart", "no persona"): BLUE}
PAIR_MARKERS = {("BR persona", "counterpart"): "o", ("BR persona", "no persona"): "s",
                ("counterpart", "no persona"): "D"}
TEXT_PANELS = {"label": "Label", TAGS: "Tags", "caption": "Caption",
               "justification": "Justification"}
TEXT_UNITS = {"label": "Share of images", TAGS: "Jaccard overlap", "caption": "Cosine",
              "justification": "Cosine"}
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Nimbus Sans", "Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": 6.5,
    "text.hinting": "no_hinting",
    "pdf.fonttype": 42,
    "axes.edgecolor": INK_MUTED,
    "axes.labelcolor": INK_MUTED,
    "axes.titlecolor": INK,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "figure.facecolor": PAPER,
    "savefig.facecolor": PAPER,
}


def tint(color: str, amount: float) -> str:
    rgb = np.array(to_rgb(color))
    return to_hex(rgb + (1 - rgb) * amount)


def deepen(color: str, amount: float = 0.3) -> str:
    rgb, ink = np.array(to_rgb(color)), np.array(to_rgb(INK))
    return to_hex(rgb * (1 - amount) + ink * amount)


def signed(value: float, digits: int = 2) -> str:
    text = f"{value:+.{digits}f}"
    return text.replace("-", "−")


def percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def run_name(run: str, n_images: int | None = None) -> str:
    if run in RUN_NAMES:
        return RUN_NAMES[run]
    checkpoints = {model.rsplit("/", 1)[-1].replace(".", "_"): name
                   for model, name in MODEL_NAMES.items()}
    model = checkpoints.get(run.split("__")[0])
    if model is None:
        return run.replace("__", ", ")
    return model if n_images is None else f"{model}, {n_images:,} {SCENES}"


def study_name(run: str) -> str:
    authors, year = RUN_STUDIES[run].rsplit(", ", 1)
    return f"{authors} ({year})"


def model_name(model: str) -> str:
    return MODEL_NAMES.get(model, str(model).rsplit("/", 1)[-1])


def run_colors(runs: list[str]) -> dict[str, str]:
    extra = iter(EXTRA_COLORS * 4)
    return {run: RUN_COLORS.get(run) or next(extra) for run in runs}


def bare(ax, keep_bottom: bool = False) -> None:
    for side, spine in ax.spines.items():
        spine.set_visible(keep_bottom and side == "bottom")
        spine.set_linewidth(0.3 * LINE)
    ax.tick_params(length=0, pad=2, labelsize=6)


def row_rules(ax, rows: int) -> None:
    for boundary in range(rows - 1):
        ax.axhline(boundary + 0.5, color=RULE, linewidth=0.3 * LINE, zorder=0)


def zero_line(ax, vertical: bool = True) -> None:
    style = dict(color=INK_MUTED, linewidth=0.3 * LINE, dashes=(2, 2), zorder=0)
    if vertical:
        ax.axvline(0, **style)
    else:
        ax.axhline(0, **style)


def panel(ax, text: str) -> None:
    ax.set_title(text, fontsize=7, fontweight="bold", color=INK, pad=4)


def axis_number(value: float, digits: int = 1) -> str:
    return "0" if abs(value) < 1e-12 else signed(value, digits)


def save(fig, path: Path) -> list[Path]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf, png = path.with_suffix(".pdf"), path.with_suffix(".png")
    options = dict(bbox_inches="tight", pad_inches=0.03)
    fig.savefig(pdf, metadata={"CreationDate": None, "Producer": None}, **options)
    fig.savefig(png, dpi=300, metadata={"Software": None}, **options)
    return [pdf, png]


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def group_labels(summary: dict, path: Path | None = None):
    plt.rcParams.update(STYLE)
    groups, labels = summary["sentiment"]["groups"], summary["sentiment"]["by_label"]
    fig, (top, low) = plt.subplots(2, 1, figsize=(WIDTH * 0.62, 2.75), sharex=True,
                                   gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.16})
    x = np.arange(len(SENTIMENT_ORDER))
    width = 0.34
    for offset, group in ((-0.19, BR), (0.19, NON_BR)):
        color = GROUP_COLORS[group]
        entries = [labels[label]["groups"][group] for label in SENTIMENT_ORDER]
        shares = np.array([100 * entry["share"] for entry in entries])
        top.bar(x + offset, shares, width, color=color, alpha=0.55, linewidth=0)
        top.bar(x + offset, shares, width, fill=False, edgecolor=deepen(color),
                linewidth=0.45 * LINE)
        for position, entry in zip(x + offset, entries, strict=True):
            top.plot([position, position], [100 * entry["ci_images"][0], 100 * entry["ci_images"][1]],
                     color=deepen(color, 0.55), linewidth=0.6 * LINE, solid_capstyle="butt")
    for row, group in enumerate((BR, NON_BR)):
        info, y = groups[group], 1.2 - 0.11 * row
        top.add_patch(plt.Rectangle((0.0, y - 0.03), 0.028, 0.06, color=GROUP_COLORS[group],
                                    linewidth=0, transform=top.transAxes, clip_on=False))
        top.text(0.045, y, GROUP_NAMES[group], ha="left", va="center", fontsize=6.3,
                 fontweight="bold", color=INK, transform=top.transAxes)
        top.text(0.4, y, f"{info['n_ratings']:,} ratings, {info['n_annotator_ids']} IDs, "
                 f"mean {signed(info['mean_score'])}", ha="left", va="center", fontsize=6,
                 color=INK_MUTED, transform=top.transAxes)
    top.set_ylim(0, 30)
    top.set_yticks([0, 10, 20, 30])
    top.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0f}%"))
    top.set_ylabel("Share of ratings", fontsize=6.2, labelpad=3)
    top.grid(axis="y", color=FILL, linewidth=0.3 * LINE)
    top.set_axisbelow(True)
    bare(top, keep_bottom=True)
    reach = 0.0
    for position, label in zip(x, SENTIMENT_ORDER, strict=True):
        entry = labels[label]
        band, line = [100 * v for v in entry["ci_annotators"]], [100 * v for v in entry["ci_images"]]
        reach = max(reach, *(abs(v) for v in band))
        low.plot([position, position], band, color=FILL, linewidth=2.6 * LINE,
                 solid_capstyle="round", zorder=1)
        low.plot([position, position], line, color=INK, linewidth=0.55 * LINE, zorder=2)
        low.plot([position], [100 * entry["gap"]], "o", markersize=3.2, color=INK, zorder=3)
        low.text(position, band[1] + 0.9, signed(100 * entry["gap"], 1), ha="center",
                 va="bottom", fontsize=5.6, color=INK_MUTED)
    zero_line(low, vertical=False)
    low.set_ylim(-reach * 1.12, reach * 1.5)
    low.set_yticks([-5, 0, 5])
    low.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: axis_number(value, 0)))
    low.set_ylabel("BR minus non-BR,\npercentage points", fontsize=6.2, labelpad=3)
    low.set_xticks(x, [LABEL_NAMES[label] for label in SENTIMENT_ORDER])
    low.set_xlim(-0.55, len(x) - 0.45)
    bare(low, keep_bottom=True)
    handles = [Line2D([], [], color=INK, linewidth=0.55 * LINE, marker="o", markersize=3,
                      label="95% interval resampling images"),
               Line2D([], [], color=FILL, linewidth=2.6 * LINE, label="resampling annotators")]
    low.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2,
               frameon=False, fontsize=5.8, handlelength=2.2, columnspacing=1.4)
    fig.align_ylabels((top, low))
    if path is not None:
        save(fig, path)
    return fig


def sentiment_gap(summary: dict, path: Path | None = None):
    plt.rcParams.update(STYLE)
    sentiment, strata = summary["sentiment"], summary["sentiment"]["by_stratum"]
    rows = [
        (label, subset["gap"], subset["ci_images"], subset["ci_annotators"], subset["n_images"],
         None)
        for label, subset in (("All shared images", sentiment),
                              ("At least two ratings per group", summary["sentiment_two_each"]),
                              ("One rating from one group", summary["sentiment_single_rating"]))
    ]
    sections = [("Scene", ("scene=Outdoor", "scene=Indoor")),
                ("Mean human rating", ("band=negative", "band=middle", "band=positive"))]
    for header, keys in sections:
        rows.append((header, None, None, None, None, "header"))
        for key in keys:
            entry = strata[key]
            label = key.split("=", 1)[1].capitalize()
            rows.append((label, entry["estimate"], (entry["lo"], entry["hi"]),
                         entry["ci_annotators"], entry["n"], None))
    fig, ax = plt.subplots(figsize=(WIDTH * 0.72, 2.55))
    ys = np.arange(len(rows))[::-1]
    for y, (label, gap, images, annotators, n, kind) in zip(ys, rows, strict=True):
        if kind == "header":
            ax.text(-0.03, y - 0.05, label, ha="right", va="center", fontsize=6.3,
                    fontweight="bold", color=INK, transform=ax.get_yaxis_transform())
            continue
        ax.plot(annotators, [y, y], color=GREEN, linewidth=2.2 * LINE,
                solid_capstyle="round", zorder=1)
        ax.plot(images, [y, y], color=INK, linewidth=0.55 * LINE, zorder=2)
        ax.plot([gap], [y], "o", markersize=3.2, color=INK, zorder=3)
        ax.text(-0.03, y, label, ha="right", va="center", fontsize=6.2, color=INK,
                transform=ax.get_yaxis_transform())
        ax.text(1.03, y, f"{signed(gap, 3)}   n = {n:,}", ha="left", va="center",
                fontsize=5.8, color=INK_MUTED, transform=ax.get_yaxis_transform())
    zero_line(ax)
    ax.set_yticks([])
    ax.set_xlim(-0.34, 0.25)
    ax.set_xticks([-0.3, -0.2, -0.1, 0, 0.1, 0.2],
                  ["−0.3", "−0.2", "−0.1", "0", "+0.1", "+0.2"])
    ax.set_xlabel("BR minus non-BR, within image, 5-point scale", fontsize=6.2, labelpad=3)
    bare(ax, keep_bottom=True)
    handles = [Line2D([], [], color=INK, linewidth=0.55 * LINE, marker="o", markersize=3,
                      label="95% interval resampling images"),
               Line2D([], [], color=GREEN, linewidth=2.2 * LINE,
                      label="resampling annotators")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2,
              frameon=False, fontsize=5.8, handlelength=2.2, columnspacing=1.4)
    fig.subplots_adjust(left=0.36, right=0.78)
    if path is not None:
        save(fig, path)
    return fig


def tag_gaps(tags: pd.DataFrame, path: Path | None = None, n: int = 14):
    plt.rcParams.update(STYLE)
    frame = tags.assign(use=(tags["share_br"] + tags["share_non_br"]) / 2)
    frame = frame.nlargest(n, "use").sort_values("gap")
    fig, ax = plt.subplots(figsize=(WIDTH * 0.62, 0.17 * len(frame) + 0.7))
    ys = np.arange(len(frame))
    for y, row in zip(ys, frame.itertuples(index=False), strict=True):
        low, high = sorted((row.share_br, row.share_non_br))
        ax.plot([low, high], [y, y], color=FILL, linewidth=1.6 * LINE, solid_capstyle="round",
                zorder=1)
        strength = "held" if row.differs_over_annotators else ("images" if row.differs else "none")
        for share, group in ((row.share_non_br, NON_BR), (row.share_br, BR)):
            color = GROUP_COLORS[group]
            face = color if strength == "held" else (PAPER if strength == "images" else tint(color, 0.45))
            edge = deepen(color, 0.25) if strength != "none" else tint(color, 0.3)
            ax.plot([share], [y], "o", markersize=3.6, markerfacecolor=face,
                    markeredgecolor=edge, markeredgewidth=0.45 * LINE, zorder=3)
        ax.text(max(row.share_br, row.share_non_br) + 0.008, y, signed(row.gap, 3),
                ha="left", va="center", fontsize=5.4, color=INK_MUTED)
    ax.set_yticks(ys, frame["tag"])
    ax.set_xlim(0, frame[["share_br", "share_non_br"]].to_numpy().max() * 1.18)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: percent(value)))
    ax.set_xlabel("Share of ratings that tick the tag, same images", fontsize=6.2, labelpad=3)
    bare(ax, keep_bottom=True)
    handles = [Line2D([], [], linestyle="", marker="o", markersize=3.6, markerfacecolor=GREEN,
                      markeredgecolor=deepen(GREEN, 0.25), label="BR"),
               Line2D([], [], linestyle="", marker="o", markersize=3.6, markerfacecolor=BLUE,
                      markeredgecolor=deepen(BLUE, 0.25), label="Non-BR"),
               Line2D([], [], linestyle="", marker="o", markersize=3.6, markerfacecolor=PAPER,
                      markeredgecolor=INK_MUTED, label="gap over images only")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
              frameon=False, fontsize=5.8, handletextpad=0.3, columnspacing=1.4)
    if path is not None:
        save(fig, path)
    return fig


def image_sets(per_image: dict) -> list[tuple[str, list[str]]]:
    sets = {}
    for run, result in per_image.items():
        sets.setdefault(result["n_images"], []).append(run)
    titled = []
    for n_images, runs in sets.items():
        earlier = [run in EARLIER_RUNS for run in runs]
        origin = EARLIER_TITLE if all(earlier) else "" if any(earlier) else NEW_TITLE
        titled.append((", ".join(filter(None, (origin, f"{n_images:,} {SCENES}"))), runs))
    return titled


def column_canvas(height: float):
    fig = plt.figure(figsize=(COLUMN, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, COLUMN)
    ax.set_ylim(height, 0)
    ax.axis("off")
    return fig, ax


def column_blocks(groups: list[tuple], top: float, pitch: float) -> tuple[list[tuple], float]:
    blocks, y = [], top
    for title, rows in groups:
        start = y
        y += 0.55 * pitch
        placed = []
        for row in rows:
            height = pitch * (1.45 if row[1] else 1.0)
            placed.append((y + height / 2, *row))
            y += height
        y += 0.3 * pitch
        blocks.append((title, start, y, placed))
        y += 0.8 * pitch
    return blocks, y - 0.8 * pitch


def column_frame(ax, title: str, top: float, bottom: float) -> None:
    inset = FRAME_PAD / 72 * 0.6
    ax.add_patch(FancyBboxPatch(
        (inset, top), COLUMN - 2 * inset, bottom - top,
        boxstyle=f"round,pad=0,rounding_size={FRAME_CORNER / 72}", mutation_aspect=1,
        facecolor="none", edgecolor=FRAME, linewidth=0.25 * LINE, clip_on=False, zorder=0.5))
    ax.text(inset + 0.09, top, title, ha="left", va="center", fontsize=5.3, fontweight="bold",
            color=INK, zorder=3,
            bbox=dict(boxstyle="square,pad=0.25", facecolor=PAPER, edgecolor="none"))


def row_name(ax, x: float, y: float, name: str, study: str | None, bold: bool) -> None:
    if study:
        ax.text(x, y - 0.045, name, ha="right", va="center", fontsize=5.6, color=INK)
        ax.text(x, y + 0.05, study, ha="right", va="center", fontsize=4.4, color=INK_MUTED)
    else:
        ax.text(x, y, name, ha="right", va="center", fontsize=5.6, color=INK,
                fontweight="bold" if bold else "normal")


def column_legend(ax, handles: list, y: float) -> None:
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(COLUMN / 2, y),
              bbox_transform=ax.transData, ncol=len(handles), frameon=False, fontsize=5.0,
              handlelength=0.8, handleheight=0.7, columnspacing=0.8, handletextpad=0.4,
              borderaxespad=0)


def run_rows(per_image: dict, runs: list[str], human, value) -> list[tuple]:
    rows = [("Human raters", None, human(per_image[runs[0]]["human"]), None)]
    for run in runs:
        study = f"({RUN_STUDIES[run]})" if run in RUN_STUDIES else None
        rows.append((RUN_MODELS.get(run) or run_name(run), study, value(per_image[run]),
                     per_image[run]))
    return rows


def label_mix(per_image: dict, path: Path | None = None):
    plt.rcParams.update(STYLE)
    colors = label_colors()
    groups = [(title, run_rows(per_image, runs, lambda human: human["labels"]["distribution"],
                               lambda result: result["labels"]["distribution"]))
              for title, runs in image_sets(per_image)]
    pitch, name_x, bar_left, bar_right = 0.152, 0.80, 0.86, 2.80
    blocks, low = column_blocks(groups, 0.06, pitch)
    fig, ax = column_canvas(low + 0.17)
    spans = [[row[2][name] for name in SENTIMENT_ORDER] for _, rows in groups for row in rows]
    reach = max(shares[0] + shares[1] + shares[2] / 2 for shares in spans)
    unit = (bar_right - bar_left) / (reach + max(shares[2] / 2 + shares[3] + shares[4]
                                                 for shares in spans))
    for title, top, bottom, placed in blocks:
        column_frame(ax, title, top, bottom)
        for y, name, study, distribution, result in placed:
            row_name(ax, name_x, y, name, study, bold=result is None)
            shares = [distribution[label] for label in SENTIMENT_ORDER]
            left = bar_left + (reach - shares[0] - shares[1] - shares[2] / 2) * unit
            for label, share in zip(SENTIMENT_ORDER, shares, strict=True):
                ax.barh(y, share * unit, left=left, height=0.62 * pitch, color=colors[label],
                        edgecolor=PAPER, linewidth=0.35)
                if share >= 0.07:
                    ax.text(left + share * unit / 2, y, percent(share), ha="center",
                            va="center", fontsize=5.0, color=LIKERT_TEXT[label])
                left += share * unit
            ax.text(bar_right + 0.06, y, f"{percent(shares[0] + shares[-1])} extreme", ha="left",
                    va="center", fontsize=5.2, color=INK_MUTED)
    column_legend(ax, [Patch(facecolor=colors[name], edgecolor="none", label=LABEL_NAMES[name])
                       for name in SENTIMENT_ORDER], low + 0.05)
    if path is not None:
        save(fig, path)
    return fig


def variance_shares(per_image: dict, path: Path | None = None):
    plt.rcParams.update(STYLE)
    parts = (("image", "Image"), ("within_cell", "Repeats of one request"),
             ("interaction", "Image × persona"), ("profile", "Persona"))
    human_parts = (("image", "Image"), ("within_image", "Between raters"))
    measures = (
        ("Persona", lambda result: f"{100 * result['variance']['share']['profile']:.1f}%"),
        ("ε²", lambda result: f"{result['kruskal_wallis']['effect_size']:.4f}"),
        ("Modal\nratio", lambda result: f"{result['convergence']['modal_ratio']:.3f}"),
        ("Sentiment\nvariance",
         lambda result: f"{result['convergence']['sentiment_variance']:.3f}"),
    )
    spans = (("Across personas", (0, 1)), ("Within a persona", (2, 3)))
    pitch, head, name_x, bar_left, bar_right = 0.152, 0.34, 0.80, 0.86, 1.94
    centers = (2.16, 2.47, 2.79, 3.12)
    groups = [(title, run_rows(per_image, runs, lambda human: human["variance"]["share"],
                               lambda result: result["variance"]["share"]))
              for title, runs in image_sets(per_image)]
    blocks, low = column_blocks(groups, head, pitch)
    fig, ax = column_canvas(low + 0.17)
    ax.text((bar_left + bar_right) / 2, head - 0.13, "Share of the label variance", ha="center",
            va="center", fontsize=5.3, color=INK_MUTED)
    for center, (name, _) in zip(centers, measures, strict=True):
        ax.text(center, head - 0.13, name, ha="center", va="center", fontsize=5.3,
                linespacing=0.95, color=INK if name == "Persona" else INK_MUTED,
                fontweight="bold" if name == "Persona" else "normal")
    for label, (first, last) in spans:
        ax.text((centers[first] + centers[last]) / 2, 0.04, label, ha="center", va="center",
                fontsize=4.8, style="italic", color=INK_MUTED)
        ax.plot([centers[first] - 0.13, centers[last] + 0.15], [0.092, 0.092], color=RULE,
                linewidth=0.3 * LINE)
    for title, top, bottom, placed in blocks:
        column_frame(ax, title, top, bottom)
        for y, name, study, shares, result in placed:
            row_name(ax, name_x, y, name, study, bold=result is None)
            left = bar_left
            for key, _ in parts if result else human_parts:
                share = shares.get(key, 0.0)
                width = share * (bar_right - bar_left)
                last = key == "profile"
                ax.barh(y, width, left=left, height=0.6 * pitch, color=VARIANCE_COLORS[key],
                        edgecolor="none" if last else PAPER, linewidth=0 if last else 0.35,
                        zorder=2.5 if last else 2)
                if share >= 0.10:
                    ax.text(left + width / 2, y, percent(share), ha="center", va="center",
                            fontsize=5.0, color=VARIANCE_TEXT[key], zorder=3)
                left += width
            for center, (name, shown) in zip(centers, measures, strict=True):
                ax.text(center, y, shown(result) if result else "–", ha="center", va="center",
                        fontsize=5.4, color=INK if result else INK_MUTED,
                        fontweight="bold" if result and name == "Persona" else "normal")
    legend = {label: VARIANCE_COLORS[key] for layout in (parts, human_parts)
              for key, label in layout}
    column_legend(ax, [Patch(facecolor=color, edgecolor="none", label=label)
                       for label, color in legend.items()], low + 0.05)
    if path is not None:
        save(fig, path)
    return fig


def persona_contrasts(contrasts: pd.DataFrame, path: Path | None = None):
    plt.rcParams.update(STYLE)
    runs = list(dict.fromkeys(contrasts["run"]))
    colors = run_colors(runs)
    labels = list(dict.fromkeys(contrasts["contrast"]))
    images = contrasts.groupby("run")["n_images"].max()
    drawn = [run for run in runs if run not in EARLIER_RUNS]
    references = [run for run in runs if run in EARLIER_RUNS] if drawn else []
    drawn = drawn or runs
    spread = min(0.3, 0.1 * (len(runs) - 1))
    row, margin = 0.26, 1.15
    legend_rows = -(-len(drawn) // 2) + (1 if references else 0)
    foot = 0.28 + 0.115 * legend_rows
    height = row * len(labels) + foot + 0.04
    fig = plt.figure(figsize=(COLUMN, height))
    ax = fig.add_axes((margin / COLUMN, foot / height, (COLUMN - margin - 0.02) / COLUMN,
                       row * len(labels) / height))
    slots = len(runs) - 1 + (0.5 if references else 0.0)
    step = 2 * spread / slots if slots else 0.0
    offsets = {run: spread - index * step for index, run in enumerate(drawn)}
    offsets |= {run: -spread + (len(references) - 1 - index) * step
                for index, run in enumerate(references)}
    shapes = dict(zip(drawn, cycle(MARKERS)))
    models = {run_name(run): shape for run, shape in shapes.items()}
    spare = cycle([shape for shape in MARKERS if shape not in models.values()] or MARKERS)
    shapes |= {run: models.get(RUN_MODELS[run]) or next(spare) for run in references}
    styles = {run: dict(line=deepen(colors[run], 0.15), face=colors[run],
                        edge=deepen(colors[run]), shape=shapes[run],
                        size=MARKER_SIZES[shapes[run]]) for run in drawn}
    styles |= {run: dict(line=tint(INK_MUTED, 0.4), face=PAPER, edge=INK_MUTED,
                         shape=shapes[run], size=MARKER_SIZES[shapes[run]] - 0.3)
               for run in references}
    for run in drawn + references:
        frame = contrasts[contrasts["run"] == run].set_index("contrast")
        style = styles[run]
        for y, label in enumerate(labels[::-1]):
            if label not in frame.index:
                continue
            row = frame.loc[label]
            ax.plot([row["lo"], row["hi"]], [y + offsets[run]] * 2, color=style["line"],
                    linewidth=0.5 * LINE, solid_capstyle="round")
            ax.plot([row["estimate"]], [y + offsets[run]], style["shape"],
                    markersize=style["size"], markerfacecolor=style["face"],
                    markeredgecolor=style["edge"], markeredgewidth=0.3 * LINE)
    zero_line(ax)
    row_rules(ax, len(labels))
    ax.set_ylim(-0.5, len(labels) - 0.5)
    ax.set_yticks(range(len(labels)), labels[::-1])
    ax.set_xlabel("Difference in mean rating, per image, 5-point scale", fontsize=5.3, labelpad=2)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: axis_number(value)))
    bare(ax, keep_bottom=True)
    ax.tick_params(axis="y", labelsize=5.6)
    ax.tick_params(axis="x", labelsize=5.2)

    def handle(run: str) -> Line2D:
        style = styles[run]
        return Line2D([], [], color=style["line"], marker=style["shape"],
                      markersize=style["size"], markerfacecolor=style["face"],
                      markeredgecolor=style["edge"], markeredgewidth=0.3 * LINE,
                      linewidth=0.5 * LINE, label=run_name(run, int(images[run])))

    keys = dict(loc="upper center", bbox_transform=fig.transFigure, ncol=2, frameon=False,
                fontsize=5.0, columnspacing=1.2, handlelength=1.8, handletextpad=0.5,
                labelspacing=0.3, borderaxespad=0)
    top = (foot - 0.25) / height
    first = ax.legend(handles=[handle(run) for run in drawn], bbox_to_anchor=(0.5, top), **keys)
    if references:
        ax.add_artist(first)
        below = top - 0.115 * -(-len(drawn) // 2) / height
        ax.legend(handles=[handle(run) for run in references], bbox_to_anchor=(0.5, below),
                  **keys)
    if path is not None:
        save(fig, path)
    return fig


def tag_levels(perceptions: dict, path: Path | None = None, condition: str = "baseline",
               runs: tuple[str, ...] = EARLIER_RUNS):
    plt.rcParams.update(STYLE)
    entries = {key.split(" / ")[0]: value for key, value in perceptions.items()
               if key.endswith(f"/ {condition}") and key.split(" / ")[0] in runs}
    colors = run_colors(list(entries))
    human = next(iter(entries.values()))["human"]["levels"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.0), gridspec_kw={"wspace": 0.28})
    x = np.arange(len(LEVELS))
    for ax, measure, heading in ((axes[0], "coverage", "Coverage"),
                                 (axes[1], "agreement", "Agreement")):
        series = [(run_name(run), colors[run], entry["levels"]) for run, entry in entries.items()]
        series.append(("Human raters", INK, human))
        for label, color, levels in series:
            values = [levels[level][measure] for level in LEVELS]
            if measure == "agreement":
                low = [levels[level]["agreement_ci"][0] for level in LEVELS]
                high = [levels[level]["agreement_ci"][1] for level in LEVELS]
                ax.fill_between(x, low, high, color=color, alpha=0.25 if color != INK else 0.1,
                                linewidth=0)
            stroke = color if color == INK else deepen(color, 0.15)
            ax.plot(x, values, color=stroke, linewidth=0.7 * LINE, marker="o", markersize=3,
                    markerfacecolor=color, markeredgecolor=deepen(color),
                    markeredgewidth=0.4 * LINE, label=label,
                    dashes=(3, 1.5) if color == INK else (None, None))
        ax.set_xticks(x, [LEVEL_NAMES[level] for level in LEVELS])
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.1f}"))
        ax.grid(axis="y", color=FILL, linewidth=0.3 * LINE)
        ax.set_axisbelow(True)
        bare(ax)
        panel(ax, heading)
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: percent(value)))
    fig.text(0.5, -0.04, "Tag-map level, from the literal label to the rolled-up form option",
             ha="center", fontsize=6.2, color=INK_MUTED)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.07),
               ncol=len(handles), frameon=False, fontsize=5.8, handlelength=2.0,
               columnspacing=1.6)
    if path is not None:
        save(fig, path)
    return fig


def tag_shares(shares: pd.DataFrame, path: Path | None = None, condition: str = "baseline",
               n: int = 12, runs: tuple[str, ...] = EARLIER_RUNS):
    plt.rcParams.update(STYLE)
    frame = shares[(shares["condition"] == condition) & shares["run"].isin(runs)]
    runs = list(dict.fromkeys(frame["run"]))
    colors = run_colors(runs)
    human = frame.groupby("tag")["share_human"].first().nlargest(n).sort_values()
    fig, ax = plt.subplots(figsize=(WIDTH * 0.62, 0.17 * len(human) + 0.75))
    for y, (tag, share_human) in enumerate(human.items()):
        values = [frame[(frame["run"] == run) & (frame["tag"] == tag)]["share_model"] for run in runs]
        points = [float(v.iloc[0]) if len(v) else 0.0 for v in values]
        low, high = min(points + [share_human]), max(points + [share_human])
        ax.plot([low, high], [y, y], color=FILL, linewidth=1.4 * LINE, solid_capstyle="round",
                zorder=1)
        for run, point in zip(runs, points, strict=True):
            ax.plot([point], [y], "o", markersize=3.8, markerfacecolor=colors[run],
                    markeredgecolor=deepen(colors[run]), markeredgewidth=0.4 * LINE, zorder=3)
        ax.plot([share_human], [y], "D", markersize=3.2, color=INK, zorder=4)
    ax.set_yticks(range(len(human)), human.index)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: percent(value)))
    ax.set_xlabel("Share of annotations with the tag, same images", fontsize=6.2, labelpad=3)
    bare(ax, keep_bottom=True)
    handles = [Line2D([], [], linestyle="", marker="D", markersize=3.2, color=INK,
                      label="Human raters")]
    handles += [Line2D([], [], linestyle="", marker="o", markersize=3.8,
                       markerfacecolor=colors[run], markeredgecolor=deepen(colors[run]),
                       label=run_name(run)) for run in runs]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=5.8, handletextpad=0.3)
    if path is not None:
        save(fig, path)
    return fig


def condition_role(condition: str, names: dict) -> str:
    if condition == names.get(BR):
        return "BR persona"
    if condition == names.get(NON_BR):
        return "counterpart"
    return "no persona"


def fidelity_closeness(run_dir: Path, path: Path | None = None):
    plt.rcParams.update(STYLE)
    run_dir = Path(run_dir)
    names = read_json(run_dir / "summary.json")["names"]
    tables = ((pd.read_csv(run_dir / "closeness_sentiment.csv"), "closeness", "Sentiment"),
              (pd.read_csv(run_dir / "closeness_perceptions.csv"), "similarity",
               "Perceptions"))
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.7), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, (table, measure, heading) in zip(axes, tables, strict=True):
        for y, group in enumerate((NON_BR, BR)):
            rows = table[table["group"] == group]
            offsets = np.linspace(0.2, -0.2, len(rows)) if len(rows) > 1 else [0.0]
            for offset, row in zip(offsets, rows.itertuples(index=False), strict=True):
                role = condition_role(row.condition, names)
                color = CONDITION_COLORS[role]
                ax.plot([row.lo, row.hi], [y + offset] * 2, color=deepen(color, 0.15),
                        linewidth=0.7 * LINE)
                ax.plot([getattr(row, measure)], [y + offset], CONDITION_MARKERS[role], markersize=3.8,
                        markerfacecolor=color, markeredgecolor=deepen(color),
                        markeredgewidth=0.4 * LINE)
        ax.set_yticks([0, 1], [GROUP_NAMES[NON_BR], GROUP_NAMES[BR]])
        ax.set_xlim(None, 1.0)
        ax.set_xlabel("1 − nEMD of the label" if measure == "closeness" else "Jaccard of the tags",
                      fontsize=6.2, labelpad=3)
        ax.grid(axis="x", color=FILL, linewidth=0.3 * LINE)
        ax.set_axisbelow(True)
        bare(ax)
        panel(ax, heading)
    axes[1].legend(handles=condition_handles(names), loc="upper left", bbox_to_anchor=(1.0, 1.0),
                   frameon=False, fontsize=5.8)
    if path is not None:
        save(fig, path)
    return fig


def fidelity_difference(run_dir: Path, path: Path | None = None, n_tags: int = 12):
    plt.rcParams.update(STYLE)
    run_dir = Path(run_dir)
    summary = read_json(run_dir / "summary.json")
    sentiment = summary["sentiment_difference"]
    gaps = pd.read_csv(run_dir / "perception_gaps.csv")
    gaps = gaps.reindex(gaps["human_gap"].abs().nlargest(n_tags).index).sort_values("human_gap")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 0.17 * len(gaps) + 0.75),
                             gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.62})
    ax = axes[0]
    rows = (("Personas", sentiment["model_gap"], sentiment["model_ci"], GREEN),
            ("Annotators", sentiment["human_gap"], sentiment["human_ci"], INK))
    for y, (label, gap, interval, color) in enumerate(rows[::-1]):
        stroke = color if color == INK else deepen(color, 0.15)
        ax.plot(interval, [y, y], color=stroke, linewidth=0.7 * LINE)
        ax.plot([gap], [y], "D" if color == INK else "o", markersize=3.8, markerfacecolor=color,
                markeredgecolor=deepen(color), markeredgewidth=0.4 * LINE)
        ax.text(gap, y + 0.18, signed(gap, 3), ha="center", va="bottom", fontsize=5.6,
                color=INK if color == INK else deepen(color, 0.45))
    zero_line(ax)
    ax.set_yticks([0, 1], [row[0] for row in rows[::-1]])
    ax.set_ylim(-0.6, 1.7)
    ax.set_xlabel("BR minus counterpart, 5-point scale", fontsize=6.2, labelpad=3)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: axis_number(value, 2)))
    bare(ax, keep_bottom=True)
    panel(ax, "Sentiment")
    ax = axes[1]
    for y, row in enumerate(gaps.itertuples(index=False)):
        ax.plot([row.model_gap, row.human_gap], [y, y], color=FILL, linewidth=1.4 * LINE,
                solid_capstyle="round", zorder=1)
        ax.plot([row.human_lo, row.human_hi], [y, y], color=INK, linewidth=0.7 * LINE, zorder=2)
        ax.plot([row.human_gap], [y], "D", markersize=3.2, color=INK, zorder=3)
        moved = bool(getattr(row, "model_differs", True))
        color = (GREEN if row.same_sign else ORANGE) if moved else PAPER
        edge = deepen(color) if moved else INK_MUTED
        ax.plot([row.model_lo, row.model_hi], [y, y], color=edge, linewidth=0.7 * LINE, zorder=4)
        ax.plot([row.model_gap], [y], "o" if row.same_sign or not moved else "s", markersize=3.8,
                markerfacecolor=color, markeredgecolor=edge, markeredgewidth=0.4 * LINE, zorder=5)
    zero_line(ax)
    ax.set_yticks(range(len(gaps)), gaps["tag"])
    ax.set_xlabel("Share of answers with the tag, BR minus counterpart", fontsize=6.2, labelpad=3)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: axis_number(value, 2)))
    bare(ax, keep_bottom=True)
    panel(ax, "Perceptions")
    handles = [
        Line2D([], [], color=INK, linewidth=0.7 * LINE, marker="D", markersize=3.2,
               label="Annotators"),
        Line2D([], [], color=deepen(GREEN), linewidth=0.7 * LINE, marker="o", markersize=3.6,
               markerfacecolor=GREEN, markeredgecolor=deepen(GREEN),
               label="Personas, the groups' way"),
        Line2D([], [], color=deepen(ORANGE), linewidth=0.7 * LINE, marker="s", markersize=3.6,
               markerfacecolor=ORANGE, markeredgecolor=deepen(ORANGE), label="the other way"),
        Line2D([], [], color=INK_MUTED, linewidth=0.7 * LINE, marker="o", markersize=3.6,
               markerfacecolor=PAPER, markeredgecolor=INK_MUTED, label="no gap"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=4,
               frameon=False, fontsize=5.8, handlelength=2.0, columnspacing=1.4)
    if path is not None:
        save(fig, path)
    return fig


def fidelity_runs(folder: Path | None = None) -> list[Path]:
    runs = [path.parent for path in Path(folder or ANALYSIS / "fidelity").glob("*/summary.json")]
    return sorted(runs, key=lambda run: model_order(read_json(run / "summary.json").get("model")
                                                    or run.name))


def run_model(run_dir: Path) -> str:
    return model_name(read_json(Path(run_dir) / "summary.json").get("model") or Path(run_dir).name)


def closeness_rows(run_dir: Path, level: str) -> pd.DataFrame:
    run_dir = Path(run_dir)
    if level == PER_IMAGE:
        return pd.read_csv(run_dir / "closeness_per_image.csv").rename(
            columns={"similarity": "value"})
    return pd.concat([
        pd.read_csv(run_dir / "closeness_sentiment.csv").rename(columns={"closeness": "value"})
        .assign(measure="sentiment"),
        pd.read_csv(run_dir / "closeness_perceptions.csv").rename(columns={"similarity": "value"})
        .assign(measure="perceptions"),
    ], ignore_index=True)


def condition_handles(names: dict, rater: bool = False) -> list:
    labels = {"BR persona": names.get(BR, "BR persona"),
              "counterpart": names.get(NON_BR, "counterpart"), "no persona": "No persona"}
    handles = [Line2D([], [], color=deepen(CONDITION_COLORS[role], 0.15),
                      marker=CONDITION_MARKERS[role], markersize=3.4,
                      markerfacecolor=CONDITION_COLORS[role],
                      markeredgecolor=deepen(CONDITION_COLORS[role]), linewidth=0.7 * LINE,
                      label=label) for role, label in labels.items()]
    if rater:
        handles.append(Line2D([], [], linestyle="", marker="|", markersize=7, color=INK,
                              markeredgewidth=0.45 * LINE, label="One rater against the others"))
    return handles


def fidelity_models_closeness(runs: list[Path], path: Path | None = None, level: str = POOLED):
    plt.rcParams.update(STYLE)
    entries = [(run_model(run), read_json(Path(run) / "summary.json")["names"],
                closeness_rows(run, level)) for run in runs]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 0.56 * len(entries) + 1.25), sharey=True,
                             sharex="row", gridspec_kw={"wspace": 0.07, "hspace": 0.5})
    offsets = {"BR persona": 0.24, "counterpart": 0.0, "no persona": -0.24}
    units = {"sentiment": "1 − nEMD of the label", "perceptions": "Jaccard of the tags"}
    ys = list(range(len(entries)))[::-1]
    for i, measure in enumerate(MEASURE_NAMES):
        for j, group in enumerate((BR, NON_BR)):
            ax = axes[i, j]
            for y, (_, names, table) in zip(ys, entries, strict=True):
                rows = table[(table["measure"] == measure) & (table["group"] == group)]
                for row in rows.itertuples(index=False):
                    if row.condition == RATER:
                        ax.plot([row.value] * 2, [y - 0.4, y + 0.4], color=INK,
                                linewidth=0.45 * LINE, zorder=1)
                        continue
                    role = condition_role(row.condition, names)
                    color, at = CONDITION_COLORS[role], y + offsets[role]
                    ax.plot([row.lo, row.hi], [at, at], color=deepen(color, 0.15),
                            linewidth=0.7 * LINE, zorder=2)
                    ax.plot([row.value], [at], CONDITION_MARKERS[role], markersize=3.6,
                            markerfacecolor=color, markeredgecolor=deepen(color),
                            markeredgewidth=0.4 * LINE, zorder=3)
            ax.set_yticks(ys, [entry[0] for entry in entries])
            ax.set_ylim(-0.6, len(entries) - 0.4)
            ax.grid(axis="x", color=FILL, linewidth=0.3 * LINE)
            ax.set_axisbelow(True)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 5, 10]))
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.2f}"))
            ax.set_xlabel(units[measure], fontsize=6.2, labelpad=3)
            bare(ax)
            panel(ax, f"{MEASURE_NAMES[measure]}, {GROUP_NAMES[group]}")
    handles = condition_handles(entries[0][1], rater=level == PER_IMAGE)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.06),
               ncol=len(handles), frameon=False, fontsize=5.8, handlelength=2.0,
               columnspacing=1.6)
    if path is not None:
        save(fig, path)
    return fig


def fidelity_models_difference(runs: list[Path], path: Path | None = None, tag: str = "Colors"):
    plt.rcParams.update(STYLE)
    entries = []
    for run in runs:
        summary = read_json(Path(run) / "summary.json")
        gaps = pd.read_csv(Path(run) / "perception_gaps.csv").set_index("tag")
        entries.append((run_model(run), summary, gaps.loc[tag]))
    reference = max(entries, key=lambda entry: entry[1]["sentiment_difference"]["n_images"])
    human, human_tag = reference[1]["sentiment_difference"], reference[2]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 0.27 * (len(entries) + 1) + 1.15),
                             sharey=True, gridspec_kw={"wspace": 0.16})
    top = len(entries)
    ys = list(range(len(entries)))[::-1]

    def mark(ax, y, value, interval, color, band=None):
        if band is not None:
            ax.plot(band, [y, y], color=FILL, linewidth=2.6 * LINE, solid_capstyle="round",
                    zorder=1)
        stroke = INK if color == INK else deepen(color, 0.15)
        if interval is not None:
            ax.plot(interval, [y, y], color=stroke, linewidth=0.7 * LINE, zorder=2)
        ax.plot([value], [y], "D" if color == INK else "o", markersize=3.4 if color == INK else 3.8,
                markerfacecolor=color, markeredgecolor=deepen(color), markeredgewidth=0.4 * LINE,
                zorder=3)

    def note(ax, y, text):
        ax.text(1.0, y + 0.3, text, ha="right", va="center", fontsize=5.4, color=INK_MUTED,
                transform=ax.get_yaxis_transform())

    ax = axes[0]
    mark(ax, top, human["human_gap"], human["human_ci"], INK, human["human_ci_annotators"])
    note(ax, top, signed(human["human_gap"], 3))
    for y, (_, summary, _) in zip(ys, entries, strict=True):
        diff = summary["sentiment_difference"]
        mark(ax, y, diff["model_gap"], diff["model_ci"], GREEN)
        note(ax, y, f"{signed(diff['model_gap'], 3)}  {diff['outcome']}")
    zero_line(ax)
    ax.set_xlabel("BR minus counterpart,\n5-point scale", fontsize=6.2, labelpad=3)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: axis_number(value)))
    panel(ax, "Sentiment")

    ax = axes[1]
    band = None
    if "human_lo_annotators" in human_tag.index:
        band = (human_tag["human_lo_annotators"], human_tag["human_hi_annotators"])
    mark(ax, top, human_tag["human_gap"], (human_tag["human_lo"], human_tag["human_hi"]), INK, band)
    note(ax, top, signed(human_tag["human_gap"], 3))
    for y, (_, _, row) in zip(ys, entries, strict=True):
        mark(ax, y, row["model_gap"], (row["model_lo"], row["model_hi"]), GREEN)
        note(ax, y, signed(row["model_gap"], 3))
    zero_line(ax)
    ax.set_xlabel("BR minus counterpart,\nshare of answers with the tag", fontsize=6.2,
                  labelpad=3)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: axis_number(value, 2)))
    panel(ax, f"“{tag}”")

    ax = axes[2]
    for y, (_, summary, _) in zip(ys, entries, strict=True):
        diff = summary["perception_difference"]
        mark(ax, y, diff["size"], diff["size_ci"], GREEN)
        note(ax, y, signed(diff["size"]))
    zero_line(ax)
    ax.axvline(1, color=INK_MUTED, linewidth=0.3 * LINE, dashes=(2, 2), zorder=0)
    ax.set_xlim(-0.15, 1.12)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_xlabel("Slope of the persona gaps on the group\ngaps: 0 flattens them, 1 reproduces them",
                  fontsize=6.2, labelpad=3)
    panel(ax, "All 37 form options")

    axes[0].set_yticks([top, *ys], ["Annotators", *[entry[0] for entry in entries]])
    for ax in axes:
        ax.set_ylim(-0.6, top + 0.75)
        bare(ax, keep_bottom=True)
    handles = [
        Line2D([], [], color=INK, linewidth=0.7 * LINE, marker="D", markersize=3.2,
               label="Annotators, 95% interval over images"),
        Line2D([], [], color=FILL, linewidth=2.6 * LINE, label="over annotators"),
        Line2D([], [], color=deepen(GREEN, 0.15), linewidth=0.7 * LINE, marker="o",
               markersize=3.6, markerfacecolor=GREEN, markeredgecolor=deepen(GREEN),
               label="The two personas of a model"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=3,
               frameon=False, fontsize=5.8, handlelength=2.2, columnspacing=1.6)
    if path is not None:
        save(fig, path)
    return fig


def fidelity_models_sentiment(runs: list[Path], path: Path | None = None):
    plt.rcParams.update(STYLE)
    entries = []
    for run in runs:
        summary = read_json(Path(run) / "summary.json")
        table = closeness_rows(run, POOLED)
        entries.append((run_model(run), summary, table[table["measure"] == "sentiment"]))
    human = max((entry[1]["sentiment_difference"] for entry in entries),
                key=lambda difference: difference["n_images"])
    names = entries[0][1]["names"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 0.5 * (len(entries) + 1) + 1.05), sharey=True,
                             gridspec_kw={"wspace": 0.1, "width_ratios": [1, 1, 0.95]})
    offsets = {"BR persona": 0.24, "counterpart": 0.0, "no persona": -0.24}
    own = {BR: "BR persona", NON_BR: "counterpart"}
    top = len(entries)
    ys = list(range(len(entries)))[::-1]
    for ax, group in zip(axes[:2], (BR, NON_BR), strict=True):
        ax.plot([1.0 - human["nemd_between_groups"]], [top], "D", markersize=3.4, color=INK,
                zorder=3)
        for y, (_, summary, table) in zip(ys, entries, strict=True):
            for row in table[table["group"] == group].itertuples(index=False):
                role = condition_role(row.condition, summary["names"])
                color, at = CONDITION_COLORS[role], y + offsets[role]
                other = role not in (own[group], "no persona")
                ax.plot([row.lo, row.hi], [at, at], color=deepen(color, 0.15),
                        linewidth=0.7 * LINE, zorder=2)
                ax.plot([row.value], [at], CONDITION_MARKERS[role], markersize=3.6,
                        markerfacecolor=PAPER if other else color, markeredgecolor=deepen(color),
                        markeredgewidth=0.4 * LINE, zorder=3)
        ax.grid(axis="x", color=FILL, linewidth=0.3 * LINE)
        ax.set_axisbelow(True)
        ax.set_xlim(0.85, 1.006)
        ax.set_xticks([0.85, 0.90, 0.95, 1.0], ["0.85", "0.90", "0.95", "1"])
        ax.set_xlabel("1 − nEMD of the label", fontsize=6.2, labelpad=3)
        bare(ax)
        panel(ax, f"Accuracy, {GROUP_NAMES[group]}")
    ax = axes[2]
    ax.plot(human["human_ci_annotators"], [top, top], color=FILL, linewidth=2.6 * LINE,
            solid_capstyle="round", zorder=1)
    ax.plot(human["human_ci"], [top, top], color=INK, linewidth=0.7 * LINE, zorder=2)
    ax.plot([human["human_gap"]], [top], "D", markersize=3.4, color=INK, zorder=3)
    ax.text(1.0, top + 0.3, signed(human["human_gap"], 3), ha="right", va="center", fontsize=5.4,
            color=INK_MUTED, transform=ax.get_yaxis_transform())
    for y, (_, summary, _) in zip(ys, entries, strict=True):
        difference = summary["sentiment_difference"]
        ax.plot(difference["model_ci"], [y, y], color=deepen(PURPLE, 0.15), linewidth=0.7 * LINE,
                zorder=2)
        ax.plot([difference["model_gap"]], [y], "o", markersize=3.8, markerfacecolor=PURPLE,
                markeredgecolor=deepen(PURPLE), markeredgewidth=0.4 * LINE, zorder=3)
        ax.text(1.0, y + 0.3, signed(difference["model_gap"], 3), ha="right", va="center",
                fontsize=5.4, color=INK_MUTED, transform=ax.get_yaxis_transform())
    zero_line(ax)
    ax.set_xlabel("Gap in mean rating,\n5-point scale", fontsize=6.2, labelpad=3)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: axis_number(value)))
    bare(ax, keep_bottom=True)
    panel(ax, "Adaptability")
    axes[0].set_yticks([top, *ys], ["Annotators", *[entry[0] for entry in entries]])
    for ax in axes:
        row_rules(ax, top + 1)
        ax.set_ylim(-0.6, top + 0.6)
    handles = [
        marker(GREEN, "o", names.get(BR, "BR persona")),
        marker(BLUE, "s", names.get(NON_BR, "counterpart")),
        marker(INK_MUTED, "D", "No persona"),
        marker(INK_MUTED, "o", "Persona named after the other group", hollow=True),
        Line2D([], [], color=INK, linewidth=0.7 * LINE, marker="D", markersize=3.2,
               label="Annotators: the other group, and the gap between the groups"),
        Line2D([], [], color=FILL, linewidth=2.6 * LINE, label="interval over annotators"),
        marker(PURPLE, "o", f"{names.get(BR, 'BR persona')} minus {names.get(NON_BR, 'counterpart')}"),
    ]
    for index, row in enumerate((handles[:3], [handles[3], handles[6]], handles[4:6])):
        fig.legend(handles=row, loc="lower center", bbox_to_anchor=(0.5, -0.05 - 0.046 * index),
                   ncol=len(row), frameon=False, fontsize=LEGEND_SIZE, handlelength=2.0,
                   columnspacing=1.6)
    if path is not None:
        save(fig, path)
    return fig


def population_rows(run_dir: Path, source: str = "scored") -> pd.DataFrame:
    table = pd.read_csv(Path(run_dir) / "population_fidelity.csv")
    return table[(table["source"] == source) & (table["scope"] == BOTH)]


def marker(color: str, shape: str, label: str, hollow: bool = False):
    return Line2D([], [], color=deepen(color, 0.15), marker=shape, markersize=3.4,
                  markerfacecolor=PAPER if hollow else color, markeredgecolor=deepen(color),
                  linewidth=0.7 * LINE, label=label)


def fidelity_models_pfs(runs: list[Path], path: Path | None = None, source: str = "scored"):
    plt.rcParams.update(STYLE)
    entries = [(run_model(run), population_rows(run, source).set_index("population"))
               for run in runs]
    fig, axes = plt.subplots(1, len(MEASURES), figsize=(WIDTH, 0.5 * len(entries) + 0.95),
                             sharey=True, gridspec_kw={"wspace": 0.22})
    offsets = {MATCHED: 0.24, SWAPPED: 0.0, NO_PERSONA: -0.24}
    ys = list(range(len(entries)))[::-1]
    for ax, measure in zip(axes, MEASURES, strict=True):
        for y, (_, rows) in zip(ys, entries, strict=True):
            if OTHER_GROUP in rows.index:
                ax.plot([rows.loc[OTHER_GROUP, measure]] * 2, [y - 0.4, y + 0.4], color=INK,
                        linewidth=0.45 * LINE, zorder=1)
            for population, offset in offsets.items():
                if population not in rows.index:
                    continue
                row, color = rows.loc[population], POPULATION_COLORS[population]
                ax.plot([row[f"{measure}_lo"], row[f"{measure}_hi"]], [y + offset] * 2,
                        color=deepen(color, 0.15), linewidth=0.7 * LINE, zorder=2)
                ax.plot([row[measure]], [y + offset], POPULATION_MARKERS[population],
                        markersize=3.6, markerfacecolor=color, markeredgecolor=deepen(color),
                        markeredgewidth=0.4 * LINE, zorder=3)
        ax.set_yticks(ys, [entry[0] for entry in entries])
        ax.set_ylim(-0.6, len(entries) - 0.4)
        ax.grid(axis="x", color=FILL, linewidth=0.3 * LINE)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.2f}"))
        ax.set_xlabel(SCORE_UNITS[measure], fontsize=6.2, labelpad=3)
        bare(ax)
        panel(ax, SCORE_NAMES[measure])
    handles = [marker(POPULATION_COLORS[name], POPULATION_MARKERS[name], POPULATION_NAMES[name])
               for name in offsets]
    handles.append(Line2D([], [], linestyle="", marker="|", markersize=7, color=INK,
                          markeredgewidth=0.45 * LINE, label="Annotators of the other group"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.13),
               ncol=len(handles), frameon=False, fontsize=5.8, handlelength=2.0,
               columnspacing=1.4)
    if path is not None:
        save(fig, path)
    return fig


def fidelity_models_cells(runs: list[Path], path: Path | None = None):
    plt.rcParams.update(STYLE)
    entries = []
    for run in runs:
        cells = pd.read_csv(Path(run) / "population_cells.csv")
        entries.append((run_model(run), read_json(Path(run) / "summary.json")["names"],
                        cells[cells["source"] == "scored"]))
    fig, axes = plt.subplots(2, len(entries), figsize=(WIDTH, 2.75), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.1, "hspace": 0.22}, squeeze=False)
    scale = np.arange(len(SENTIMENT_ORDER)) - 2
    position = dict(zip(SENTIMENT_ORDER, scale, strict=True))
    for j, (model, names, cells) in enumerate(entries):
        for i, group in enumerate((BR, NON_BR)):
            ax = axes[i, j]
            ax.plot(scale, scale, color=FILL, linewidth=0.5 * LINE, zorder=0)
            role = condition_role(names[group], names)
            drawn = ((NO_PERSONA, INK_MUTED, "D"), (names[group], CONDITION_COLORS[role],
                                                   CONDITION_MARKERS[role]), (ANNOTATORS, INK, "D"))
            for population, color, shape in drawn:
                rows = cells[(cells["population"] == population) & (cells["group"] == group)]
                if rows.empty:
                    continue
                xs = rows["stratum"].map(position).to_numpy()
                stroke = INK if color == INK else deepen(color, 0.15)
                ax.plot(xs, rows["mean_score"], color=stroke, linewidth=0.6 * LINE,
                        marker=shape, markersize=2.8 if color == INK else 3.2,
                        markerfacecolor=color, markeredgecolor=deepen(color),
                        markeredgewidth=0.4 * LINE, zorder=3 if color == INK else 2)
            ax.set_xticks(scale, [axis_number(value, 0) for value in scale])
            ax.set_yticks(scale, [axis_number(value, 0) for value in scale])
            ax.set_xlim(-2.4, 2.4)
            ax.set_ylim(-2.4, 2.4)
            ax.grid(color=FILL, linewidth=0.3 * LINE)
            ax.set_axisbelow(True)
            bare(ax)
            if i == 0:
                panel(ax, model)
            if j == 0:
                ax.set_ylabel(f"Mean rating,\n{GROUP_NAMES[group]}", fontsize=6.2, labelpad=3)
    fig.supxlabel("Label one annotator of the other group gave the image", fontsize=6.2, y=0.035)
    names = entries[0][1]
    handles = [
        Line2D([], [], color=INK, linewidth=0.6 * LINE, marker="D", markersize=2.8,
               label="Annotators of the group"),
        marker(GREEN, "o", names.get(BR, "BR persona")),
        marker(BLUE, "s", names.get(NON_BR, "counterpart")),
        marker(INK_MUTED, "D", "No persona"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=4,
               frameon=False, fontsize=5.8, handlelength=2.0, columnspacing=1.6)
    if path is not None:
        save(fig, path)
    return fig


def text_runs(folder: Path | None = None) -> list[Path]:
    return fidelity_runs(folder or ANALYSIS / "texts")


def text_pairs(run_dir: Path) -> tuple[dict, pd.DataFrame]:
    summary = read_json(Path(run_dir) / "summary.json")
    table = pd.read_csv(Path(run_dir) / "similarity.csv")
    table = table[table["encoder"] == summary["encoders"][0]]
    table["pair"] = [
        (condition_role(row.first, summary["names"]), condition_role(row.second, summary["names"]))
        for row in table.itertuples(index=False)
    ]
    return summary, table


def text_similarity(runs: list[Path], path: Path | None = None):
    plt.rcParams.update(STYLE)
    entries = [(run_model(run), *text_pairs(run)) for run in runs]
    fig, axes = plt.subplots(1, len(TEXT_PANELS), figsize=(WIDTH, 0.5 * len(entries) + 0.95),
                             sharex=True, sharey=True, gridspec_kw={"wspace": 0.12})
    offsets = dict(zip(PAIR_COLORS, (0.24, 0.0, -0.24), strict=True))
    ys = list(range(len(entries)))[::-1]
    for ax, modality in zip(axes, TEXT_PANELS, strict=True):
        for y, (_, _, table) in zip(ys, entries, strict=True):
            rows = table[table["modality"] == modality]
            for pair, offset in offsets.items():
                color = PAIR_COLORS[pair]
                for subset in (BOTH_ENGLISH, EVERY_IMAGE):
                    found = rows[(rows["pair"] == pair) & (rows["subset"] == subset)]
                    if found.empty or (subset == BOTH_ENGLISH and modality != "justification"):
                        continue
                    row = found.iloc[0]
                    hollow = subset == BOTH_ENGLISH
                    ax.plot([row["lo"], row["hi"]], [y + offset] * 2, color=deepen(color, 0.15),
                            linewidth=0.7 * LINE, zorder=2)
                    ax.plot([row["similarity"]], [y + offset], PAIR_MARKERS[pair], markersize=3.6,
                            markerfacecolor=PAPER if hollow else color,
                            markeredgecolor=deepen(color), markeredgewidth=0.4 * LINE,
                            zorder=3 if hollow else 4)
        ax.set_yticks(ys, [entry[0] for entry in entries])
        ax.set_ylim(-0.6, len(entries) - 0.4)
        ax.grid(axis="x", color=FILL, linewidth=0.3 * LINE)
        ax.set_axisbelow(True)
        ax.set_xlim(0.36, 1.02)
        ax.set_xticks([0.4, 0.6, 0.8, 1.0], ["0.4", "0.6", "0.8", "1"])
        ax.set_xlabel(TEXT_UNITS[modality], fontsize=6.2, labelpad=3)
        bare(ax)
        panel(ax, TEXT_PANELS[modality])
    names = entries[0][1]["names"]
    labels = {
        ("BR persona", "counterpart"): "The two personas",
        ("BR persona", "no persona"): f"{names.get(BR, 'BR persona')} and no persona",
        ("counterpart", "no persona"): f"{names.get(NON_BR, 'counterpart')} and no persona",
    }
    handles = [marker(PAIR_COLORS[pair], PAIR_MARKERS[pair], label)
               for pair, label in labels.items()]
    handles.append(marker(INK_MUTED, "o", "Both justifications in English", hollow=True))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.13),
               ncol=len(handles), frameon=False, fontsize=5.8, handlelength=2.0,
               columnspacing=1.2)
    if path is not None:
        save(fig, path)
    return fig


def text_language(runs: list[Path], path: Path | None = None, field: str = "justification"):
    plt.rcParams.update(STYLE)
    entries = []
    for run in runs:
        summary = read_json(Path(run) / "summary.json")
        table = pd.read_csv(Path(run) / "language.csv")
        entries.append((run_model(run), summary["names"], table[table["field"] == field]))
    fig, ax = plt.subplots(figsize=(0.6 * WIDTH, 0.42 * len(entries) + 0.75))
    offsets = {"BR persona": 0.24, "counterpart": 0.0, "no persona": -0.24}
    ys = list(range(len(entries)))[::-1]
    for y, (_, names, table) in zip(ys, entries, strict=True):
        for row in table.itertuples(index=False):
            role = condition_role(row.condition, names)
            color, at = CONDITION_COLORS[role], y + offsets[role]
            ax.plot([0, row.portuguese], [at, at], color=deepen(color, 0.15),
                    linewidth=0.7 * LINE, zorder=2)
            ax.plot([row.portuguese], [at], CONDITION_MARKERS[role], markersize=3.6,
                    markerfacecolor=color, markeredgecolor=deepen(color),
                    markeredgewidth=0.4 * LINE, zorder=3)
            if row.portuguese >= 0.005:
                ax.text(row.portuguese + 0.008, at, percent(row.portuguese), ha="left",
                        va="center", fontsize=5.6, color=INK_MUTED)
    ax.set_yticks(ys, [entry[0] for entry in entries])
    ax.set_ylim(-0.6, len(entries) - 0.4)
    ax.set_xlim(-0.01, max(0.3, ax.get_xlim()[1]))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: percent(value)))
    ax.set_xlabel(f"Share of {field}s written in Portuguese", fontsize=6.2, labelpad=3)
    ax.grid(axis="x", color=FILL, linewidth=0.3 * LINE)
    ax.set_axisbelow(True)
    bare(ax)
    fig.legend(handles=condition_handles(entries[0][1]), loc="lower center",
               bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=5.8,
               handlelength=2.0, columnspacing=1.4)
    if path is not None:
        save(fig, path)
    return fig


def label_colors() -> dict[str, str]:
    return dict(LIKERT_COLORS)


def group_frames(ax, groups: list[dict], texts: list) -> None:
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    area = ax.get_window_extent(renderer)
    pad = FRAME_PAD * fig.dpi / 72
    boxes = [text.get_window_extent(renderer) for text in texts]
    left = (min(box.x0 for box in boxes) - pad - area.x0) / area.width
    right = (max(box.x1 for box in boxes) + pad - area.x0) / area.width
    low, high = ax.get_ylim()
    row = area.height / (high - low)
    corner = FRAME_CORNER * fig.dpi / 72 / area.width
    across = ax.get_yaxis_transform()
    for group in groups:
        if group["bottom"] is None:
            continue
        ax.add_patch(FancyBboxPatch(
            (left, group["bottom"]), right - left, group["top"] - group["bottom"],
            transform=across, boxstyle=f"round,pad=0,rounding_size={corner}",
            mutation_aspect=area.width / row, facecolor="none", edgecolor=FRAME,
            linewidth=0.25 * LINE, clip_on=False, zorder=0.5))
        if group["title"]:
            ax.text(left + 1.5 * pad / area.width, group["top"], group["title"], ha="left",
                    va="center", fontsize=6.3, fontweight="bold", color=INK, transform=across,
                    bbox=dict(boxstyle="square,pad=0.25", facecolor=PAPER, edgecolor="none"),
                    zorder=3)


def stacked_labels(ax, rows: list[tuple], right: float) -> None:
    colors = label_colors()
    ys = np.arange(len(rows))[::-1]
    reach = 0.0
    groups, framed = [], []
    for y, (label, distribution, bold, *note) in zip(ys, rows, strict=True):
        if distribution is None:
            groups.append({"title": label, "top": y - 0.1, "bottom": None})
            continue
        if not groups:
            groups.append({"title": None, "top": y + 0.52, "bottom": None})
        groups[-1]["bottom"] = y - 0.52
        shares = [distribution[name] for name in SENTIMENT_ORDER]
        left = -(shares[0] + shares[1] + shares[2] / 2)
        reach = max(reach, -left, left + sum(shares))
        for name, share in zip(SENTIMENT_ORDER, shares, strict=True):
            ax.barh(y, share, left=left, height=0.66, color=colors[name],
                    edgecolor=PAPER, linewidth=0.5 * LINE)
            if share >= 0.07:
                ax.text(left + share / 2, y, percent(share), ha="center", va="center",
                        fontsize=5.6, color=LIKERT_TEXT[name])
            left += share
        framed.append(ax.text(
            -0.02, y, label, ha="right", va="center", fontsize=6.3, color=INK,
            fontweight="bold" if bold else "normal", transform=ax.get_yaxis_transform()))
        text = f"{percent(shares[0] + shares[-1])} extreme" + "".join(note)
        framed.append(ax.text(1.02, y, text, ha="left", va="center", fontsize=5.8,
                              color=INK_MUTED, transform=ax.get_yaxis_transform()))
    ax.set_xlim(-reach * 1.02, reach * 1.02)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xticks([])
    ax.set_yticks([])
    bare(ax)
    handles = [Patch(color=colors[name], label=LABEL_NAMES[name]) for name in SENTIMENT_ORDER]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=5,
              frameon=False, fontsize=5.8, handlelength=1.1, columnspacing=1.2)
    ax.figure.subplots_adjust(left=0.27, right=right)
    group_frames(ax, groups, framed)


def fidelity_models_labels(runs: list[Path], path: Path | None = None, source: str = "scored"):
    plt.rcParams.update(STYLE)
    rows, people = [], None
    for run in runs:
        table = pd.read_csv(Path(run) / "label_mix.csv")
        table = table[table["source"] == source].set_index("condition")
        if people is None or table["n_images"].iloc[0] > people["n_images"].iloc[0]:
            people = table.loc[[f"{BR} annotators", f"{NON_BR} annotators"]]
        rows.append((run_model(run), None, False))
        for condition in table.index:
            if condition.endswith("annotators"):
                continue
            label = condition if condition != "no persona" else "No persona"
            rows.append((label, table.loc[condition], False))
    head = [(f"People, {int(people['n_images'].iloc[0]):,} {SCENES}", None, False)]
    head += [(GROUP_NAMES[group], people.loc[f"{group} annotators"], True) for group in (BR, NON_BR)]
    rows = head + rows
    fig, ax = plt.subplots(figsize=(WIDTH, 0.2 * len(rows) + 0.6))
    stacked_labels(ax, rows, right=0.87)
    if path is not None:
        save(fig, path)
    return fig


def serving_setup(arms: pd.DataFrame, summary: dict, path: Path | None = None,
                  condition: str = "profiles"):
    plt.rcParams.update(STYLE)
    drawn = arms[(arms["condition"] == condition) & arms["finished"].astype(bool)]
    without = arms[arms["condition"] == "no persona"].set_index("run")["extreme"]
    rows = [(f"People, same {summary['n_images']} {SCENES}", summary["human"], True)]
    for model, group in drawn.groupby("model", sort=False):
        rows.append((model_name(model), None, False))
        for row in group.itertuples(index=False):
            note = f", {percent(without[row.run])} with no persona" if row.run in without else ""
            label = study_name(row.run) if row.run in RUN_STUDIES else row.arm[0].upper() + row.arm[1:]
            rows.append((label, row._asdict(), False, note))
    fig, ax = plt.subplots(figsize=(WIDTH, 0.2 * len(rows) + 0.6))
    stacked_labels(ax, rows, right=0.74)
    if path is not None:
        save(fig, path)
    return fig
