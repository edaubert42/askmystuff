"""The page and its three files, served by the app: what they load, what they leave out."""

import re

from fastapi.testclient import TestClient

from api.support import GITHUB, TRACK

STATIC = ("page.css", "page.js")


def test_the_home_page_and_its_static_files_are_served(client: TestClient) -> None:
    home = client.get("/")

    assert home.status_code == 200
    assert home.headers["content-type"].startswith("text/html")
    assert '<abbr title="Read The F*** Manual">RTFM</abbr>' in home.text
    assert "Posez la question." in home.text
    for name, kind in zip(STATIC, ("text/css", "javascript"), strict=True):
        response = client.get(f"/static/{name}")
        assert response.status_code == 200, name
        assert kind in response.headers["content-type"], name
        assert response.text.strip(), name


def test_the_page_loads_nothing_from_outside_the_app(client: TestClient) -> None:
    html = client.get("/").text
    files = [html, *(client.get(f"/static/{name}").text for name in STATIC)]

    assert re.findall(r"<script[^>]+src=\"([^\"]+)\"", html) == ["/static/page.js"]
    assert re.findall(r"<link\b[^>]+href=\"([^\"]+)\"", html) == ["/static/page.css"]
    for text in files:
        assert not re.search(r"@import|@font-face|//cdn|googleapis|gstatic", text)
        assert set(re.findall(r"(?:https?:)?//[\w.-]+\.[a-z]{2,}[^\s\"'<>)]*", text)) <= {
            GITHUB,
            TRACK,
        }
    assert f'href="{GITHUB}"' in html


def test_the_served_page_has_the_ragga_button_but_nothing_from_spotify(client: TestClient) -> None:
    html = client.get("/").text
    css = client.get("/static/page.css").text
    script = client.get("/static/page.js").text

    assert "deux méthodes" not in html.lower()
    assert "ragga" in html
    assert "<iframe" not in html
    assert re.findall(r"<script\b", html) == ["<script"]  # page.js alone
    assert "spotify" not in html.lower() and "spotify" not in css.lower()
    assert script.count(TRACK) == 1  # the track is one constant of page.js
