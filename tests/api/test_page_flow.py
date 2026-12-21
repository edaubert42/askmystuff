"""The page in a browser: empty state, loading, answer, refusal, the card to choose from."""

import re

import pytest
from playwright.sync_api import Page, expect

from api.support import (
    APOS,
    PRINTER,
    QUESTION,
    TV,
    FakeModel,
    hold_the_model,
    sent_bodies,
    submit,
)
from askmystuff.llm import LLMError

# --- the empty state ------------------------------------------------------------------------------


def test_the_empty_state_has_the_eyebrow_the_headline_the_lede_and_the_field(page: Page) -> None:
    expect(page.locator(".eyebrow")).to_contain_text("manuels constructeur")
    expect(page.locator("h1")).to_have_text("RTFM ? Plus besoin. Posez la question.")
    expect(page.locator("h1 abbr")).to_have_attribute("title", "Read The F*** Manual")
    expect(page.locator(".lede")).to_contain_text(f"Un LLM peut lire un manuel entier d{APOS}un")
    expect(page.locator("#question")).to_have_attribute("aria-label", "Votre question")
    expect(page.locator("#answer .card")).to_have_count(0)


def test_chips_show_a_french_name_and_an_icon_by_slug_else_the_label_and_a_generic_icon(
    page: Page,
) -> None:
    chips = page.locator("#devices .chip")

    expect(chips).to_have_text(["Auto", "Imprimante", "TV", "Gadget"])
    expect(chips.nth(0).locator("use")).to_have_attribute("href", "#auto")
    expect(chips.nth(1).locator("use")).to_have_attribute("href", "#printer")
    expect(chips.nth(2).locator("use")).to_have_attribute("href", "#tv")
    expect(chips.nth(3).locator("use")).to_have_attribute("href", "#generic")


def test_auto_is_selected_by_default_and_the_page_remembers_a_device_picked(page: Page) -> None:
    chips = page.locator("#devices .chip")
    expect(chips.nth(0)).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#devices .chip[aria-pressed=true]")).to_have_count(1)

    chips.nth(2).click()
    page.reload()

    expect(page.locator("#devices .chip").nth(2)).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#devices .chip").nth(0)).to_have_attribute("aria-pressed", "false")


def test_three_try_questions_fill_the_field_and_pick_their_device(page: Page) -> None:
    tries = page.locator(".try button")
    expect(tries).to_have_count(3)
    expect(page.locator(".try h2")).to_have_text("Essayez")

    page.locator("#devices .chip").nth(2).click()
    tries.nth(0).click()

    expect(page.locator("#question")).to_have_value(
        f"Le voyant d{APOS}encre clignote en orange, que faire ?"
    )
    expect(page.locator("#devices .chip").nth(1)).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#answer .card")).to_have_count(0)  # it fills the field, not asks


# --- loading, answer, refusal ---------------------------------------------------------------------


def test_the_loading_state_shows_the_card_and_the_stages_while_waiting(
    page: Page, model: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = hold_the_model(model, monkeypatch)
    page.locator("#devices .chip").nth(1).click()  # the printer: nothing to detect

    submit(page)

    card = page.locator("#answer .card[aria-busy=true]")
    expect(card).to_contain_text("Lecture du manuel…")
    expect(card.locator(".skel")).to_have_count(3)
    expect(card.locator(".trace")).to_contain_text("recherche hybride")
    expect(card.locator(".trace")).not_to_contain_text("détection")
    expect(page.locator(".detected .tag")).to_have_text("Imprimante · Epson ET-2830")
    expect(page.locator(".hero")).to_be_hidden()
    release.set()
    expect(page.locator("#answer .card[aria-busy=true]")).to_have_count(0)


def test_the_answer_links_its_pages_to_the_manual_in_a_new_tab(page: Page) -> None:
    submit(page)

    card = page.locator("#answer .card")
    expect(card.locator("p")).to_have_text("Ouvrez le capot p. 2. Puis fermez-le p. 1.")
    pdf = f"https://example.test/{PRINTER}.pdf"
    for link, number in (
        (card.locator("p a.cite"), [2, 1]),
        (card.locator(".sources a.src"), [2, 1]),
    ):
        expect(link).to_have_text([f"p. {n}" for n in number])
        for i, n in enumerate(number):
            expect(link.nth(i)).to_have_attribute("href", f"{pdf}#page={n}")
            expect(link.nth(i)).to_have_attribute("target", "_blank")
            expect(link.nth(i)).to_have_attribute("rel", re.compile("noopener"))
    expect(card.locator(".sources")).to_contain_text("Dans le manuel")


def test_the_answer_shows_bold_italic_and_lists_not_their_marks_nor_any_html(
    page: Page, model: FakeModel
) -> None:
    lines = ["* le **niveau** d'encre, 2 * 3", "- la touche *Muet* <b>x</b>"]
    model.reply = "\n".join([f"Vérifiez [{PRINTER} p.1] - puis :", *lines])

    submit(page)

    answer = page.locator("#answer .card > p")
    expect(answer).to_have_text(
        "Vérifiez p. 1 - puis :\n• le niveau d'encre, 2 * 3\n• la touche Muet <b>x</b>"
    )
    expect(answer.locator("strong")).to_have_text("niveau")
    expect(answer.locator("em")).to_have_text("Muet")


def test_the_trace_shows_each_stage_as_its_share_of_the_total_then_the_cost(page: Page) -> None:
    page.locator("#devices .chip").nth(1).click()  # a device picked: no detection stage
    with page.expect_response("**/ask") as reply:
        submit(page)
    t = reply.value.json()["timings"]

    boxes = page.locator("#answer .card .trace > div")
    expect(boxes).to_have_count(4)
    expect(boxes.nth(0)).to_contain_text("embed")
    expect(boxes.nth(1)).to_contain_text("recherche hybride")
    expect(boxes.nth(1)).to_contain_text("5 passages")
    expect(boxes.nth(2)).to_contain_text("fake-model")
    expect(boxes.nth(2)).to_contain_text("1280 tokens")
    expect(boxes.nth(2).locator("b")).to_have_text(re.compile(r"^\d+(,\d)? (ms|s) · 1280 tokens$"))
    expect(boxes.nth(3)).to_have_text("coût0,004 $")
    for box, stage in zip(range(3), ("embed_s", "search_s", "model_s"), strict=True):
        width = boxes.nth(box).locator("i").evaluate("e => parseFloat(e.style.width)")
        assert width == pytest.approx(100 * t[stage] / t["total_s"], abs=0.1)


def test_with_auto_the_trace_starts_with_the_detection_and_the_cost_adds_it(page: Page) -> None:
    with page.expect_response("**/ask") as reply:
        submit(page)
    t = reply.value.json()["timings"]

    boxes = page.locator("#answer .card .trace > div")
    expect(boxes).to_have_count(5)
    expect(boxes.nth(0)).to_contain_text("détection")
    expect(boxes.nth(0).locator("b")).to_have_text(re.compile(r"^\d+ ms$"))
    expect(boxes.nth(1)).to_contain_text("embed")
    expect(boxes.nth(4)).to_have_text("coût0,005 $")  # 0,0042 + 0,0008
    width = boxes.nth(0).locator("i").evaluate("e => parseFloat(e.style.width)")
    assert width == pytest.approx(100 * t["detect_s"] / t["total_s"], abs=0.1)


def test_a_refusal_says_not_in_the_manual_with_its_trace(page: Page, model: FakeModel) -> None:
    model.reply = "NOT_FOUND"

    submit(page)

    card = page.locator("#answer .card.refused")
    expect(card.locator("h3")).to_have_text("Pas dans le manuel.")
    expect(card).to_contain_text("manuel du Epson ET-2830 ne répondent pas à cette question")
    expect(card).to_contain_text("askmystuff ne devine pas.")
    expect(card.locator("a")).to_have_count(0)
    expect(card.locator(".trace > div")).to_have_count(5)  # with the detection, under Auto


def test_a_failure_is_said_in_french_and_the_field_stays(page: Page, model: FakeModel) -> None:
    model.error = LLMError("quota")

    submit(page)

    expect(page.locator("#answer .card")).to_contain_text("Pas de réponse cette fois")
    expect(page.locator("#question")).to_have_value(QUESTION)


def test_with_auto_the_question_is_sent_without_a_device_and_the_device_found_is_shown(
    page: Page,
) -> None:
    bodies = sent_bodies(page)

    submit(page)

    detected = page.locator(".detected")
    expect(detected).to_contain_text("Appareil détecté")
    expect(detected.locator(".tag")).to_have_text("Imprimante · Epson ET-2830")
    expect(detected.locator(".tag use")).to_have_attribute("href", "#printer")
    expect(detected.get_by_role("button", name="Changer")).to_be_visible()
    expect(page.locator("#answer .card .sources a.src").first).to_have_attribute(
        "href", f"https://example.test/{PRINTER}.pdf#page=2"
    )
    assert bodies == [{"question": QUESTION}]


def test_with_a_device_picked_the_question_is_sent_with_it_and_nothing_is_detected(
    page: Page, model: FakeModel
) -> None:
    bodies = sent_bodies(page)
    page.locator("#devices .chip").nth(2).click()

    submit(page)

    expect(page.locator(".detected .tag")).to_have_text("TV · Epson 8501")
    expect(page.locator(".detected")).not_to_contain_text("détecté")
    assert bodies == [{"device": TV, "question": QUESTION}]
    assert model.detections == 0


def test_changer_shows_the_chips_and_asks_again_with_the_one_picked(
    page: Page, model: FakeModel
) -> None:
    bodies = sent_bodies(page)
    submit(page)
    expect(page.locator("#devices")).to_be_hidden()

    page.get_by_role("button", name="Changer").click()
    expect(page.locator("#devices")).to_be_visible()
    page.locator("#devices .chip").nth(2).click()  # the TV: no other click, no new submit

    expect(page.locator(".detected .tag")).to_have_text("TV · Epson 8501")
    expect(page.locator("#answer .card .head")).to_contain_text("Réponse")
    assert bodies == [{"question": QUESTION}, {"device": TV, "question": QUESTION}]
    expect(page.locator("#devices")).to_be_hidden()


# --- no device chosen: the card to choose from ----------------------------------------------------


def test_several_devices_show_the_card_to_choose_from_and_a_click_asks_with_that_device(
    page: Page, model: FakeModel
) -> None:
    model.detection = f"{TV}\n{PRINTER}"
    bodies = sent_bodies(page)

    submit(page, "Comment activer le HDMI eARC ?")

    card = page.locator("#answer .card.pick")
    expect(card.locator("h3")).to_have_text("De quel appareil parlez-vous ?")
    expect(card).to_contain_text("Cette question peut concerner deux manuels.")
    options = card.locator("button.opt")
    expect(options).to_have_count(2)
    expect(options.nth(0)).to_contain_text("TV")  # the model's order
    expect(options.nth(0)).to_contain_text("Epson 8501")
    expect(options.nth(0).locator("use")).to_have_attribute("href", "#tv")
    expect(options.nth(1)).to_contain_text("Imprimante")
    expect(page.locator("#answer .card .sources")).to_have_count(0)  # no answer
    assert model.caps == []

    options.nth(0).click()

    expect(page.locator(".detected .tag")).to_have_text("TV · Epson 8501")
    expect(page.locator("#answer .card.pick")).to_have_count(0)
    assert bodies[-1] == {"device": TV, "question": "Comment activer le HDMI eARC ?"}
