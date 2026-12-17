"""The ragga button: a preview of Raggamuffin, loaded only on click."""

from collections.abc import Callable
from typing import Any

import pytest
from playwright.sync_api import Page, expect

from api.support import TRACK, OpenPage


@pytest.fixture
def ragga(open_page: OpenPage) -> Callable[..., Page]:
    """The home page, with Spotify's embed answered by an empty page: no network needed."""

    def open_ragga(**options: Any) -> Page:
        page = open_page(**options)
        page.context.route(
            "https://open.spotify.com/**", lambda route: route.fulfill(body="<p>embed</p>")
        )
        return page

    return open_ragga


def test_the_ragga_button_sits_at_the_right_of_the_header_with_its_label(page: Page) -> None:
    button = page.locator("header .ragga")

    expect(button).to_have_attribute("aria-expanded", "false")
    expect(button).to_have_attribute("aria-label", "Écouter un extrait : Selah Sue, Raggamuffin")
    expect(button).to_have_text("RAG… ragga ?", use_inner_text=True)
    expect(button.locator(".eq i")).to_have_count(3)
    expect(button.locator("svg use")).to_have_attribute("href", "#play")
    github, box = page.locator("header nav a[href*=github]").bounding_box(), button.bounding_box()
    assert github and box and box["x"] > github["x"]


def test_the_ragga_label_is_short_under_560_px(open_page: OpenPage) -> None:
    page = open_page(viewport={"width": 390, "height": 844})

    expect(page.locator("header .ragga .txt")).to_have_text("ragga ?", use_inner_text=True)
    assert page.evaluate("document.documentElement.scrollWidth") <= 390


def test_nothing_from_spotify_loads_before_the_click(ragga: Callable[..., Page]) -> None:
    page = ragga()
    requests: list[str] = []
    page.on("request", lambda request: requests.append(request.url))
    page.reload()
    page.wait_for_load_state("networkidle")

    assert not [url for url in requests if "spotify" in url]
    expect(page.locator("iframe")).to_have_count(0)


def test_the_click_opens_the_compact_embed_and_a_second_click_removes_it(
    ragga: Callable[..., Page],
) -> None:
    page = ragga()
    button = page.locator("header .ragga")

    button.click()

    frame = page.locator("#tune iframe")
    expect(page.locator("#tune")).to_be_visible()
    expect(frame).to_have_count(1)
    expect(frame).to_have_attribute("src", TRACK)
    expect(frame).to_have_attribute("allow", "encrypted-media")
    expect(frame).to_have_attribute("height", "80")
    expect(button).to_have_attribute("aria-expanded", "true")
    expect(button.locator("svg use")).to_have_attribute("href", "#pause")
    header, panel = page.locator("header").bounding_box(), page.locator("#tune").bounding_box()
    assert header and panel and panel["y"] >= header["y"] + 40  # under the header's bar
    button.click()
    expect(page.locator("iframe")).to_have_count(0)  # removed: the music stops
    expect(page.locator("#tune")).to_be_hidden()
    expect(button).to_have_attribute("aria-expanded", "false")


def test_escape_closes_the_panel_and_removes_the_embed(ragga: Callable[..., Page]) -> None:
    page = ragga()
    page.locator("header .ragga").click()
    expect(page.locator("#tune iframe")).to_have_count(1)

    page.keyboard.press("Escape")

    expect(page.locator("iframe")).to_have_count(0)
    expect(page.locator("#tune")).to_be_hidden()
    expect(page.locator("header .ragga")).to_have_attribute("aria-expanded", "false")


def test_no_sound_starts_without_a_click(ragga: Callable[..., Page]) -> None:
    page = ragga()
    page.keyboard.press("Escape")
    page.locator("#question").focus()
    page.wait_for_timeout(300)
    expect(page.locator("iframe")).to_have_count(0)

    page.locator("header .ragga").click()

    assert "autoplay" not in (page.locator("#tune iframe").get_attribute("src") or "")


def test_the_equaliser_moves_only_while_the_panel_is_open(ragga: Callable[..., Page]) -> None:
    page = ragga()
    bars = "document.querySelector('.ragga .eq').getAnimations({subtree: true}).length"
    assert page.evaluate(bars) == 0

    page.locator("header .ragga").click()
    assert page.evaluate(bars) == 3
    page.locator("header .ragga").click()

    assert page.evaluate(bars) == 0


def test_the_equaliser_stays_still_under_prefers_reduced_motion(ragga: Callable[..., Page]) -> None:
    page = ragga(reduced_motion="reduce")

    page.locator("header .ragga").click()

    expect(page.locator("#tune iframe")).to_have_count(1)
    assert page.evaluate("document.getAnimations({subtree: true}).length") == 0
