# numpydoc ignore=GL08

import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
from bs4 import BeautifulSoup


def _load_postprocessor() -> ModuleType:
    """Load the documentation Markdown postprocessor.

    Returns
    -------
    ModuleType
        Module containing the Markdown postprocessing functions.
    """
    script_path = (
        Path(__file__).parents[1] / "docs_scripts" / "postprocess_generated_markdown.py"
    )
    spec = importlib.util.spec_from_file_location(
        "postprocess_generated_markdown", script_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_postprocess_generated_markdown_adds_alt_text_paragraph() -> None:
    """Display image alt text beneath HTML images."""
    postprocessor = _load_postprocessor()

    result = postprocessor.postprocess_generated_markdown(
        '<div><img alt="Figure caption." height="400" src="plot.png" width="600"/></div>'
    )

    assert result == (
        '<div markdown="1"><img alt="Figure caption." src="plot.png"/>'
        "<p>Figure caption.</p></div>"
    )


def test_postprocess_generated_markdown_does_not_duplicate_alt_text_paragraph() -> None:
    """Keep existing image descriptions from appearing twice."""
    postprocessor = _load_postprocessor()

    result = postprocessor.postprocess_generated_markdown(
        '<img alt="Figure caption." src="plot.png"/><p>Figure caption.</p>'
    )

    assert result == '<img alt="Figure caption." src="plot.png"/><p>Figure caption.</p>'


@pytest.mark.skipif(shutil.which("quarto") is None, reason="Quarto is required")
def test_observation_dates_figure_captions_render(tmp_path: Path) -> None:
    """Render the tutorial's figure captions as visible text in the website.

    Parameters
    ----------
    tmp_path
        Temporary directory for the Quarto document and MkDocs website.
    """
    tutorial = (
        Path(__file__).parents[1] / "docs/tutorials/observation_data_dates.qmd"
    ).read_text(encoding="utf-8")
    captions = {
        "fig-aligned-observations": "Observation availability, March 22–30.",
        "fig-signal-forecasts": "Three panels show posterior predictive medians",
    }
    document = "---\nformat: gfm\njupyter: python3\n---\n\n"
    for label in captions:
        options = re.search(
            rf"```\{{python\}}\n(#\| label: {label}\n(?:#\|.*\n)*)", tutorial
        )
        assert options is not None
        document += (
            "```{python}\n" + options[1] + "\nimport matplotlib.pyplot as plt\n"
            "plt.plot([0, 1])\nplt.show()\n```\n\n"
        )

    docs = tmp_path / "docs"
    docs.mkdir()
    source = docs / "index.qmd"
    source.write_text(document, encoding="utf-8")
    rendered = subprocess.run(
        ["quarto", "render", str(source), "--execute-daemon", "0"],
        env={**os.environ, "QUARTO_PYTHON": sys.executable},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert rendered.returncode == 0, rendered.stdout + rendered.stderr
    postprocessor = _load_postprocessor()
    processed = postprocessor.postprocess_generated_markdown(
        source.with_suffix(".md").read_text(encoding="utf-8")
    )
    assert postprocessor.postprocess_generated_markdown(processed) == processed
    source.with_suffix(".md").write_text(processed, encoding="utf-8")
    config = tmp_path / "mkdocs.yml"
    config.write_text(
        "site_name: Caption test\nmarkdown_extensions:\n  - md_in_html\n",
        encoding="utf-8",
    )
    built = subprocess.run(
        [sys.executable, "-m", "mkdocs", "build", "-f", str(config)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert built.returncode == 0, built.stdout + built.stderr
    html = BeautifulSoup(
        (tmp_path / "site/index.html").read_text(encoding="utf-8"), "html.parser"
    )
    for label, caption_start in captions.items():
        figure = html.find(id=label)
        assert figure is not None, f"Missing figure container: {label}"
        assert figure.find("img") is not None
        caption_text = " ".join(figure.get_text().split())
        assert caption_text.count(caption_start) == 1
        assert "fig-alt=" not in caption_text
        assert "fig-cap=" not in caption_text
