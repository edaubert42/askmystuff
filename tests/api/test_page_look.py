"""The page in a browser: dark, small screens, reduced motion, the keyboard."""

import pytest
from playwright.sync_api import Page, expect

from api.support import FakeModel, OpenPage, hold_the_model, luminance, submit


@pytest.mark.parametrize("scheme", ["dark", "light"])
def test_the_page_is_dark_in_both_colour_schemes(open_page: OpenPage, scheme: str) -> None:
    page = open_page(color_scheme=scheme)

    body = page.evaluate("getComputedStyle(document.body).backgroundColor")
    ink = page.evaluate("getComputedStyle(document.body).color")
    assert luminance(body) < 0.1 and luminance(ink) > 0.7


@pytest.mark.parametrize("answered", [False, True])
def test_the_page_fits_390_px_wide(open_page: OpenPage, answered: bool) -> None:
    page = open_page(viewport={"width": 390, "height": 844})
    if answered:
        submit(page)
        expect(page.locator("#answer .trace")).to_be_visible()

    assert page.evaluate("document.documentElement.scrollWidth") <= 390


def test_nothing_animates_under_prefers_reduced_motion(
    open_page: OpenPage, model: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = hold_the_model(model, monkeypatch)
    page = open_page(reduced_motion="reduce")

    submit(page)

    expect(page.locator("#answer .skel").first).to_be_visible()
    assert page.evaluate("document.getAnimations().length") == 0
    release.set()


def test_the_loading_state_animates_otherwise(
    page: Page, model: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = hold_the_model(model, monkeypatch)

    submit(page)

    expect(page.locator("#answer .skel").first).to_be_visible()
    assert page.evaluate("document.getAnimations().length") > 0
    release.set()


def test_every_control_is_reachable_from_the_keyboard_with_a_visible_focus(page: Page) -> None:
    page.locator("#question").focus()
    ring = "e => [getComputedStyle(e).outlineStyle, parseFloat(getComputedStyle(e).outlineWidth)]"
    for _ in range(8):  # the send button, the four chips, the three questions to try
        page.keyboard.press("Tab")
        style, width = page.evaluate(f"({ring})(document.activeElement)")
        assert style != "none" and width > 0, page.evaluate("document.activeElement.outerHTML")

    page.keyboard.press("Enter")  # on the last question to try
    expect(page.locator("#question")).to_have_value("Comment réinitialiser le casque ?")
    page.locator("#question").focus()
    page.keyboard.press("Tab")
    page.keyboard.press("Enter")  # the send button submits
    expect(page.locator("#answer .card")).to_be_visible()
