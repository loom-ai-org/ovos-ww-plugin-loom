"""Write docs/img/cpu.png, and the CPU table of docs/tuning.md."""
import json
from pathlib import Path

from plot_detection import NAMES, ROOT, replace_block
from plot_style import save
from ovos_ww_plugin_loom.families import FAMILIES

RESULT = json.loads((ROOT / "benchmarks/results/cpu.json").read_text())
ROWS = RESULT["rows"]


def figure_data():
    return {family: {str(r["hop_ms"]): r["cpu_percent"] for r in ROWS if r["family"] == family and r["threads"] == 1 and not r["busy_core"]}
            for family in FAMILIES}


def alt_text():
    loads = ", ".join(f"{NAMES[r['family']]} {r['cpu_percent']} %" for r in ROWS
                      if r["threads"] == 1 and not r["busy_core"] and r["hop_ms"] == FAMILIES[r["family"]].default_hop_ms)
    return f"CPU load on a {RESULT['machine']} at the default hop_ms: {loads} of one core."


def cpu_table():
    lines = [f"Measured on a {RESULT['machine']} with loom-py-rt {RESULT['loom-py-rt']}. `*` marks the default.", "",
             "| Family | Model | `hop_ms` | `threads` | Another program uses one core | CPU load | Elapsed time for each second of audio |",
             "| :--- | :--- | ---: | ---: | :--- | ---: | ---: |"]
    for r in ROWS:
        default = "*" if r["hop_ms"] == FAMILIES[r["family"]].default_hop_ms and r["threads"] == 1 and not r["busy_core"] else ""
        lines.append(f"| `{r['family']}` | `{r['model']}` | {r['hop_ms']}{default} | {r['threads']} | {'yes' if r['busy_core'] else 'no'} | {r['cpu_percent']} % "
                     f"| {round(10 * r['wall_percent'])} ms |")
    return "\n".join(lines)


def draw(fig, theme, data):
    ax = fig.subplots()
    for color, (family, loads) in zip(theme["series"], data.items()):
        hops = [int(hop) for hop in loads]
        ax.plot(hops, list(loads.values()), "o-", color=color)
        ax.annotate(NAMES[family], (hops[-1], list(loads.values())[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", color=color)
    ax.set_xlim(0, 500)
    ax.set_ylim(0)
    ax.set_xlabel("hop_ms")
    ax.set_ylabel("CPU load (% of one core)")


if __name__ == "__main__":
    save(str(ROOT / "docs/img/cpu"), draw, figure_data())
    replace_block("docs/tuning.md", "cpu", cpu_table())
    replace_block("docs/tuning.md", "cpu-figure", f"![{alt_text()}](img/cpu.png)")
