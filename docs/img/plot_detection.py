"""Write docs/img/detection.png, and the model and detection tables of docs/models.md."""
import json
from pathlib import Path

from plot_style import save
from ovos_ww_plugin_loom.families import FAMILIES

ROOT = Path(__file__).parent.parent.parent
ROWS = json.loads((ROOT / "benchmarks/results/detection.json").read_text())["rows"]
NAMES = {"precise": "Precise", "microwakeword": "microWakeWord", "openwakeword": "openWakeWord"}


def label(row):
    return f"{row['model']} ({NAMES[row['family']]})"


def percent(cell):
    return round(100 * cell["loom"] / cell["clips"])


def figure_data():
    rows = sorted((r for r in ROWS if not r["setting"]), key=lambda row: percent(row["synthetic"]))
    return [{"label": label(r), "synthetic": percent(r["synthetic"]),
             "recordings": percent(r["recordings"]) if r["recordings"] else None} for r in rows]


def alt_text():
    data = figure_data()
    best, worst = data[-1], data[0]
    real = ", ".join(f"{d['label']} {d['recordings']} %" for d in reversed(data) if d["recordings"] is not None)
    return (f"Clips with a detection. Synthetic speech: from {best['label']} {best['synthetic']} % "
            f"to {worst['label']} {worst['synthetic']} %. Real recordings: {real}.")


def models_table():
    lines = ["| Family | Models |", "| :--- | :--- |"]
    for name, family in FAMILIES.items():
        lines.append(f"| `{name}` | " + ", ".join(f"`{model}`" for model in sorted(family.revisions)) + " |")
    return "\n".join(lines)


def detection_table():
    def cell(counts, side):
        return f"{counts[side]}/{counts['clips']}" if counts else "no clips"

    lines = ["| Family | Model | Synthetic, loom | Synthetic, original | Recordings, loom | Recordings, original "
             "| False, loom | False, original | Minutes without the word |",
             "| :--- | :--- " + "| ---: " * 7 + "|"]
    for r in ROWS:
        setting = f", `{r['setting']}`" if r["setting"] else ""
        lines.append(f"| `{r['family']}` | `{r['model']}`{setting} | {cell(r['synthetic'], 'loom')} | {cell(r['synthetic'], 'original')} "
                     f"| {cell(r['recordings'], 'loom')} | {cell(r['recordings'], 'original')} "
                     f"| {r['negative']['loom']} | {r['negative']['original']} | {r['negative']['minutes']} |")
    return "\n".join(lines)


def replace_block(page, name, text):
    """Put text between the <!-- name:start --> and <!-- name:end --> lines of a page."""
    path = ROOT / page
    start, end = f"<!-- {name}:start -->\n", f"<!-- {name}:end -->"
    before, rest = path.read_text().split(start)
    path.write_text(before + start + text + "\n" + end + rest.split(end)[1])


def draw(fig, theme, data):
    ax = fig.subplots()
    rows = range(len(data))
    ax.barh(rows, [d["synthetic"] for d in data], color=theme["series"][0], height=0.62, label="Synthetic speech")
    real = [(i, d["recordings"]) for i, d in enumerate(data) if d["recordings"] is not None]
    ax.plot([v for _, v in real], [i for i, _ in real], "D", color=theme["series"][1], markeredgecolor="white",
            label="Real recordings")
    for i, d in enumerate(data):
        ax.text(1.5, i, f"{d['synthetic']} %", va="center", color="white", fontsize=8)
    ax.set_yticks(rows, [d["label"] for d in data], color=theme["text"], fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Clips with a detection (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, 1.09), ncols=2)


if __name__ == "__main__":
    save(str(ROOT / "docs/img/detection"), draw, figure_data(), height=6.2)
    replace_block("docs/models.md", "models", models_table())
    replace_block("docs/models.md", "detection", detection_table())
    for page in ("docs/index.md", "docs/models.md"):
        replace_block(page, "detection-figure", f"![{alt_text()}](img/detection.png)")
