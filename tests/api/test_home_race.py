"""The strip under the home page's field: the whole manual against rag, from the latest results.

The tests write a small results file the way `eval.run` does, ask the real app over HTTP, and open
the page in a real browser for the bars' animation. No database is needed to read the page.
"""

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from playwright.sync_api import expect

from api.support import RESULTS, OpenPage, Write, row, submit
from askmystuff.api import create_app

TITLE = "Même question, deux méthodes"


@pytest.fixture
def home_client(results_dir: Path) -> TestClient:
    return TestClient(create_app(results_dir=results_dir))


def lanes(html: str) -> list[str]:
    """The visible text of each lane of the strip, in order."""
    found = re.findall(r'<div class="lane[^"]*">(.*?)</div>', html, flags=re.DOTALL)
    return [" ".join(re.sub(r"<[^>]+>", " ", lane).split()) for lane in found]


def bar_widths(html: str) -> list[float]:
    return [float(w) for w in re.findall(r'<i class="bar"[^>]*style="width:([\d.]+)%"', html)]


# --- criterion 1: two lanes, each mode's median latency, median cost and correctness ------------


def test_two_lanes_the_whole_manual_then_rag_with_their_medians_and_correctness(
    home_client: TestClient, write: Write
) -> None:
    write()

    response = home_client.get("/")

    assert response.status_code == 200
    html = response.text
    assert TITLE in html
    full, rag = lanes(html)
    assert full.startswith("LLM + manuel entier") and "9,0 s" in full
    assert "$0,0310" in full and "40 %" in full
    assert rag.startswith("RAG") and "3,0 s" in rag
    assert "$0,0020" in rag and "60 %" in rag


def test_the_strip_reads_the_latest_results_file_like_the_benchmark_page(
    home_client: TestClient, write: Write
) -> None:
    write("2026-11-01-gemini.jsonl", [row("rag", "q1", "single", False, 20.0, 0.5, hit=False)])
    write("2026-12-10-gemini.jsonl")

    html = home_client.get("/").text
    bench = home_client.get("/benchmark").text

    full, rag = lanes(html)
    assert "9,0 s" in full and "3,0 s" in rag
    for number in ("9,0 s", "3,0 s", "$0,0310", "$0,0020", "40 %", "60 %"):
        assert number in bench  # the figures are the benchmark page's


def test_the_baseline_of_ci_never_replaces_the_latest_run_in_the_strip(
    home_client: TestClient, write: Write
) -> None:
    write("2026-12-10-gemini.jsonl")
    slower = [row(mode, "q1", "single", True, 20.0, 0.5) for mode in ("rag", "full")]
    write("baseline-ci.jsonl", slower)

    full, rag = lanes(home_client.get("/").text)

    assert "9,0 s" in full and "3,0 s" in rag


# --- criterion 2: the bars' lengths, filled when the page opens --------------------------------


def test_a_bar_is_its_modes_median_latency_over_the_slower_ones(
    home_client: TestClient, write: Write
) -> None:
    write()

    widths = bar_widths(home_client.get("/").text)

    assert widths == [pytest.approx(100.0), pytest.approx(100 * 3 / 9, abs=0.1)]


def test_the_bars_fill_when_the_page_opens(open_page: OpenPage, write: Write) -> None:
    write()

    page = open_page()

    bars = page.locator(".race .bar")
    assert bars.count() == 2
    assert page.evaluate("document.getAnimations().length") >= 2
    expect(bars.first).to_be_visible()


def test_the_bars_are_full_length_at_once_under_prefers_reduced_motion(
    open_page: OpenPage, write: Write
) -> None:
    write()

    page = open_page(reduced_motion="reduce")

    assert page.evaluate("document.getAnimations().length") == 0
    full, rag = (page.locator(".race .bar").nth(i).bounding_box() for i in (0, 1))
    assert full is not None and rag is not None
    assert rag["width"] / full["width"] == pytest.approx(3 / 9, abs=0.02)


def test_the_strip_leaves_the_page_once_a_question_is_asked(
    open_page: OpenPage, write: Write
) -> None:
    write()
    page = open_page()
    expect(page.locator(".race")).to_be_visible()

    submit(page)

    expect(page.locator("#answer .card")).to_be_visible()
    expect(page.locator(".race")).to_be_hidden()


# --- criterion 3: under the lanes, the questions and a link to the benchmark --------------------


def test_under_the_lanes_the_number_of_questions_links_to_the_benchmark(
    home_client: TestClient, write: Write
) -> None:
    write()

    html = home_client.get("/").text

    note = re.search(r'<a class="race-note" href="/benchmark">(.*?)</a>', html, flags=re.DOTALL)
    assert note is not None
    assert note.group(1) == "Justesse jugée sur 5 questions de référence · voir le benchmark"
    assert html.index("</div>", html.index('class="lane')) < note.start()  # under the lanes


def test_the_number_of_questions_is_that_of_the_results(
    home_client: TestClient, write: Write
) -> None:
    modes = ("rag", "full")
    write(rows=[row(m, f"q{i}", "single", True, 1.0 + i, 0.1) for i in range(1, 8) for m in modes])

    assert "sur 7 questions de référence" in home_client.get("/").text


# --- criterion 4: without both modes, no strip and no made-up number ----------------------------


def assert_no_strip(client: TestClient) -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert TITLE not in response.text and 'class="race' not in response.text
    assert "<!--" not in response.text
    assert "Posez la question." in response.text


def test_without_a_results_file_there_is_no_strip(home_client: TestClient) -> None:
    assert_no_strip(home_client)


def test_without_a_results_folder_there_is_no_strip(results_dir: Path) -> None:
    assert_no_strip(TestClient(create_app(results_dir=results_dir / "missing")))


@pytest.mark.parametrize("mode", ["rag", "full"])
def test_a_file_with_one_mode_only_has_no_strip(
    home_client: TestClient, write: Write, mode: str
) -> None:
    write(rows=[r for r in RESULTS if r["mode"] == mode])

    assert_no_strip(home_client)


def test_a_mode_whose_runs_all_failed_counts_as_missing(
    home_client: TestClient, write: Write
) -> None:
    failed = [row("full", f"q{i}", "single", False, 0, 0, status="error") for i in range(1, 4)]
    write(rows=[r for r in RESULTS if r["mode"] == "rag"] + failed)

    assert_no_strip(home_client)


def test_a_file_that_is_not_a_results_file_has_no_strip(
    home_client: TestClient, results_dir: Path
) -> None:
    (results_dir / "2026-12-10-gemini.jsonl").write_text("not json\n", encoding="utf-8")

    assert_no_strip(home_client)
