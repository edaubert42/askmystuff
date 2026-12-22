"""The benchmark page: `GET /benchmark` draws the latest results file, or says there is none.

The tests write a small results file the way `eval.run` does and ask the real app over HTTP. No
database is needed: the page reads a file, and the model is never called.
"""

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.support import RESULTS, Write, row
from askmystuff.api import benchmark, create_app


@pytest.fixture
def client(results_dir: Path) -> TestClient:
    return TestClient(create_app(results_dir=results_dir))


def svgs(html: str) -> list[str]:
    return re.findall(r"<svg\b[^>]*role=\"img\".*?</svg>", html, flags=re.DOTALL)


def texts(svg: str) -> list[str]:
    return re.findall(r"<text\b[^>]*>(.*?)</text>", svg, flags=re.DOTALL)


def chart(html: str, title: str) -> str:
    (found,) = [svg for svg in svgs(html) if f'aria-label="{title}' in svg]
    return found


# --- criterion 1: the latest results file, a chart per metric ---------------------------------


def test_each_metric_has_a_chart_with_each_modes_value_written_on_its_bar(
    client: TestClient, write: Write
) -> None:
    write()

    response = client.get("/benchmark")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    html = response.text
    assert len(svgs(html)) == 5
    assert texts(chart(html, "Correctness")) == ["rag", "60%", "full", "40%"]
    assert texts(chart(html, "Correct refusals")) == ["rag", "50%", "full", "100%"]
    assert texts(chart(html, "Median latency")) == ["rag", "3.0 s", "full", "9.0 s"]
    assert texts(chart(html, "Median cost")) == ["rag", "$0.0020", "full", "$0.0310"]
    assert texts(chart(html, "Recall@5")) == ["rag", "67%"]


def test_a_bar_is_as_long_as_its_value(client: TestClient, write: Write) -> None:
    write()

    svg = chart(client.get("/benchmark").text, "Correctness")

    bars = re.findall(r"<rect\b[^>]*class=\"bar[^\"]*\"[^>]*width=\"([\d.]+)\"", svg)
    widths = [float(w) for w in bars]
    assert len(widths) == 2
    assert widths[0] / widths[1] == pytest.approx(60 / 40, rel=0.02)


def test_the_page_reads_the_latest_results_file(client: TestClient, write: Write) -> None:
    older = [row("rag", "q1", "single", False, 20.0, 0.5, hit=False)]
    write("2026-11-01-gemini.jsonl", older)
    write("2026-12-10-gemini.jsonl")

    html = client.get("/benchmark").text

    assert texts(chart(html, "Correctness")) == ["rag", "60%", "full", "40%"]
    assert "2026-12-10" in html and "2026-11-01" not in html


def test_the_baseline_of_ci_never_hides_the_latest_run(client: TestClient, write: Write) -> None:
    write("2026-12-10-gemini.jsonl")
    write("baseline-ci.jsonl", [row("rag", "q1", "single", False, 20.0, 0.5, hit=False)])

    html = client.get("/benchmark").text

    assert texts(chart(html, "Correctness")) == ["rag", "60%", "full", "40%"]
    assert "2026-12-10" in html


def test_a_mode_missing_from_the_file_has_no_bar(client: TestClient, write: Write) -> None:
    write(rows=[r for r in RESULTS if r["mode"] == "rag"])

    html = client.get("/benchmark").text

    assert texts(chart(html, "Correctness")) == ["rag", "60%"]


# --- criterion 2: inline SVG, nothing loaded, readable in both colour schemes -----------------


def test_the_charts_are_inline_svg_drawn_without_script_or_outside_resource(
    client: TestClient, write: Write
) -> None:
    write()

    html = client.get("/benchmark").text

    assert not re.search(r"<script|<img|<iframe|@import|//cdn|googleapis|gstatic", html)
    assert re.findall(r"<link\b[^>]+href=\"([^\"]+)\"", html) == ["/static/page.css"]
    external = set(re.findall(r"(?:https?:)?//[\w.-]+\.[a-z]{2,}[^\s\"'<>)]*", html))
    assert external <= {"https://github.com/edaubert42/askmystuff"}


def test_the_charts_take_their_colours_from_the_page_so_both_schemes_read(
    client: TestClient, write: Write
) -> None:
    write()
    html = client.get("/benchmark").text
    css = client.get("/static/page.css").text

    assert not re.search(r"(?:fill|stroke)=\"#|style=\"[^\"]*#", html)  # no colour fixed in a chart
    for name in ("bar", "value", "name"):  # each part has a class the stylesheet colours
        assert f".chart .{name}" in css
    assert re.search(r"\.chart \.value\s*\{[^}]*fill: var\(--ink\)", css)
    assert re.search(r"\.chart \.bar\s*\{[^}]*fill: var\(--accent-soft\)", css)  # ink reads on it


# --- criterion 3: under the charts, what the numbers rest on ----------------------------------


def test_under_the_charts_the_questions_the_model_the_date_and_the_noise_line(
    client: TestClient, write: Write
) -> None:
    write()

    html = client.get("/benchmark").text

    below = html[html.rindex("</svg>") :]
    assert "5 questions" in below
    assert "gemini-test" in below
    assert "2026-12-10" in below
    assert "With 40 questions, a gap of 1 or 2 points is noise." in below


def test_the_model_written_in_a_results_file_cannot_inject_html(
    client: TestClient, write: Write
) -> None:
    write(rows=[row("rag", "q1", "single", True, 1.0, 0.1, hit=True, model="<b>x</b>")])

    html = client.get("/benchmark").text

    assert "<b>x</b>" not in html and "&lt;b&gt;x&lt;/b&gt;" in html


# --- criterion 4: a link between the home page and this page -----------------------------------


def test_the_home_page_links_to_the_benchmark_and_the_benchmark_back_home(
    client: TestClient, write: Write
) -> None:
    write()

    home = client.get("/").text
    bench = client.get("/benchmark").text

    assert 'href="/benchmark"' in home
    assert 'href="/"' in bench


# --- criterion 5: no results file ---------------------------------------------------------------


def test_without_a_results_file_the_page_says_so_with_status_200(client: TestClient) -> None:
    response = client.get("/benchmark")

    assert response.status_code == 200
    assert "No readable results" in response.text
    assert not svgs(response.text)
    assert 'href="/"' in response.text


def test_without_a_results_folder_the_page_says_so_too(tmp_path: Path) -> None:
    app = create_app(results_dir=tmp_path / "missing")

    response = TestClient(app).get("/benchmark")

    assert response.status_code == 200
    assert "No readable results" in response.text


def test_a_file_that_is_not_a_results_file_gives_the_empty_state_not_an_error(
    client: TestClient, tmp_path: Path
) -> None:
    (tmp_path / "2026-12-10-gemini.jsonl").write_text("not json\n", encoding="utf-8")

    response = client.get("/benchmark")

    assert response.status_code == 200
    assert "No readable results" in response.text


def test_the_default_results_folder_is_the_repositorys_eval_results() -> None:
    assert Path(__file__).parents[2] / "eval" / "results" == benchmark.RESULTS_DIR
