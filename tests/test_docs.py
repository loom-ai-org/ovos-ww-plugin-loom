"""The documentation agrees with the code and with the committed result files."""
import json
import re
import sys
from pathlib import Path

import pytest

import ovos_ww_plugin_loom as plugin

ROOT = Path(__file__).parent.parent
PAGES = [ROOT / "README.md", ROOT / "AGENTS.md", *sorted((ROOT / "docs").glob("*.md"))]
sys.path.insert(0, str(ROOT / "docs/img"))
LISTENER_KEYS = {"module", "listen", "active"}


def source():
    return "".join((ROOT / "ovos_ww_plugin_loom" / name).read_text() for name in ("__init__.py", "families.py"))


def settings():
    """The keys that the code reads, and the keys of the local files."""
    keys = set(re.findall(r'config\.get\("(\w+)"', source()))
    return keys | {key for family in plugin.FAMILIES.values() for key, _ in family.files("hey_jarvis")}


def block(page, name):
    return (ROOT / page).read_text().split(f"<!-- {name}:start -->\n")[1].split(f"\n<!-- {name}:end -->")[0]


def test_generated_blocks_are_current():
    import plot_cpu
    import plot_detection
    assert block("docs/models.md", "models") == plot_detection.models_table()
    assert block("docs/models.md", "detection") == plot_detection.detection_table()
    assert block("docs/tuning.md", "cpu") == plot_cpu.cpu_table()
    for page in ("docs/index.md", "docs/models.md"):
        assert block(page, "detection-figure") == f"![{plot_detection.alt_text()}](img/detection.png)"
    assert block("docs/tuning.md", "cpu-figure") == f"![{plot_cpu.alt_text()}](img/cpu.png)"


def test_figure_data_is_current():
    import plot_cpu
    import plot_detection
    for module, name in ((plot_detection, "detection"), (plot_cpu, "cpu")):
        assert json.loads((ROOT / f"docs/img/{name}.json").read_text()) == module.figure_data()


def test_configuration_page_lists_each_setting():
    page = (ROOT / "docs/configuration.md").read_text()
    assert set(re.findall(r"^\| `(\w+)` \|", page, re.M)) == settings()


def test_documented_defaults():
    lines = re.findall(r"^\| `\w+` \|.*\|$", (ROOT / "docs/configuration.md").read_text(), re.M)
    cells = [[cell.strip() for cell in line.strip("|").split(" | ")] for line in lines]
    rows = {row[0].strip("`"): row[-2] for row in cells}  # the default is the column before the effect
    for name, family in plugin.FAMILIES.items():
        assert f"`{family.default_hop_ms}`" in rows["hop_ms"]
        assert f"`{family.default_model}`" in rows["model"]
    assert (rows["family"], rows["threads"], rows["sensitivity"], rows["trigger_level"]) == ('`"precise"`', "`1`", "`0.5`", "`3`")


def test_trigger_level_limits_on_the_tuning_page():
    def updates(level):
        return max(2, plugin.per_hop(level + 1, plugin.PreciseFamily.default_hop_ms))

    page = (ROOT / "docs/tuning.md").read_text()
    assert "`0` to `9` gives 2 active scores, `10` to `12` give 3, and `13` gives 4" in page
    assert [updates(level) for level in range(14)] == [2] * 10 + [3] * 3 + [4]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_config_examples(page):
    for text in re.findall(r"^ *```json\n(.*?)^ *```", page.read_text(), re.S | re.M):
        config = json.loads(text)
        assert set(config) <= {"listener", "hotwords"} and "hotwords" in config
        for word in config["hotwords"].values():
            assert word["module"] == "ovos-ww-plugin-loom"
            assert set(word) <= settings() | LISTENER_KEYS
            family = plugin.FAMILIES[word.get("family", "precise")]
            if "model" in word:
                assert word["model"] in family.revisions


def test_wav_example_runs(monkeypatch, capsys):
    """The script of the getting started page, with a fake engine that fires on the third chunk."""
    page = (ROOT / "docs/getting-started.md").read_text()
    code = re.search(r"```python\n(.*?)```", page, re.S).group(1)
    chunks = []

    class Engine:
        def __init__(self, key_phrase, config):
            assert config["model"] in plugin.FAMILIES[config["family"]].revisions

        def update(self, chunk):
            chunks.append(chunk)

        def found_wake_word(self):
            return len(chunks) == 3

    monkeypatch.setattr(plugin, "LoomWakeWord", Engine)
    monkeypatch.setattr(sys, "argv", ["detect.py", str(ROOT / "tests/data/hey_mycroft.wav")])
    exec(code, {})
    assert capsys.readouterr().out == "wake word at 0.38 s\n"
    assert all(len(chunk) == 4096 for chunk in chunks[:-1])


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_links(page):
    def anchors(path):
        return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in re.findall(r"^#+ (.+)$", path.read_text(), re.M)}

    for target, _, anchor in re.findall(r"\]\((?!https?://)([^)#\s]*)(#([\w-]+))?\)", page.read_text()):
        path = (page.parent / target) if target else page
        assert path.exists(), target
        if anchor:
            assert anchor in anchors(path), f"{target}#{anchor}"
