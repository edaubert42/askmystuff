"""The deployable image: built with docker, run against a real Postgres, asked for /health.

The container uses the host network so that `DATABASE_URL` (localhost, as in CI and compose.yaml)
reaches the same database as the tests.
"""

import json
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def image() -> Iterator[str]:
    tag = f"askmystuff-test-{uuid.uuid4().hex[:8]}"
    build = subprocess.run(
        ["docker", "build", "--tag", tag, str(ROOT)], capture_output=True, text=True, timeout=900
    )
    assert build.returncode == 0, build.stderr[-3000:]
    yield tag
    subprocess.run(["docker", "rmi", "--force", tag], capture_output=True)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start(image: str, database_url: str, port: int) -> str:
    started = subprocess.run(
        [
            *("docker", "run", "--detach", "--rm", "--network", "host"),
            *("--env", f"DATABASE_URL={database_url}", "--env", f"PORT={port}"),
            image,
        ],
        capture_output=True,
        text=True,
    )
    assert started.returncode == 0, started.stderr
    return started.stdout.strip()


def logs(container: str) -> str:
    done = subprocess.run(["docker", "logs", container], capture_output=True, text=True)
    return done.stdout + done.stderr


def get(url: str) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=2) as reply:
            return reply.status, reply.read()
    except urllib.error.HTTPError as error:
        return error.code, b""


def wait_for_health(container: str, port: int) -> None:
    deadline = time.monotonic() + 60
    while True:
        try:
            status, _ = get(f"http://127.0.0.1:{port}/health")
            if status == 200:
                return
        except (urllib.error.URLError, ConnectionError):
            pass
        running = subprocess.run(
            ["docker", "inspect", "--format", "{{.State.Running}}", container],
            capture_output=True,
            text=True,
        ).stdout.strip()
        assert running == "true" and time.monotonic() < deadline, (
            f"/health never answered 200:\n{logs(container)}"
        )
        time.sleep(0.3)


def test_the_container_migrates_the_database_then_answers_health_on_port(
    image: str, database_url: str
) -> None:
    port = free_port()
    container = start(image, database_url, port)
    try:
        wait_for_health(container, port)

        status, body = get(f"http://127.0.0.1:{port}/")
        assert status == 200 and b"<html" in body
        with psycopg.connect(database_url) as conn:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
                )
            }
        assert {"devices", "documents", "chunks"} <= tables
    finally:
        subprocess.run(["docker", "rm", "--force", container], capture_output=True)


def test_the_container_does_not_answer_health_when_the_database_is_unreachable(
    image: str,
) -> None:
    port = free_port()
    container = start(image, "postgresql://nobody:x@127.0.0.1:1/none?connect_timeout=1", port)
    try:
        time.sleep(5)
        try:
            status = get(f"http://127.0.0.1:{port}/health")[0]
        except (urllib.error.URLError, ConnectionError):
            status = None  # the container stopped: not healthy either
        assert status != 200
    finally:
        subprocess.run(["docker", "rm", "--force", container], capture_output=True)


def test_the_image_holds_no_dev_dependency(image: str) -> None:
    probe = (
        "import importlib.util as u;"
        "print([m for m in ('pytest', 'ruff', 'playwright', 'pyright') if u.find_spec(m)])"
    )
    done = subprocess.run(
        ["docker", "run", "--rm", "--entrypoint", "python", image, "-c", probe],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


def test_the_dockerfile_is_python_3_12_with_uv() -> None:
    text = (ROOT / "Dockerfile").read_text()
    assert re.search(r"^FROM .*python:3\.12", text, re.MULTILINE)
    assert "uv sync" in text and "--no-dev" in text and "--locked" in text


def test_railway_builds_the_dockerfile_and_checks_health() -> None:
    config = json.loads((ROOT / "railway.json").read_text())

    assert config["build"]["builder"] == "DOCKERFILE"
    assert config["build"]["dockerfilePath"] == "Dockerfile"
    assert config["deploy"]["healthcheckPath"] == "/health"


def test_the_readme_has_a_deploy_section_with_the_variables() -> None:
    readme = (ROOT / "README.md").read_text()
    section = readme.partition("\n## Deploy")[2].split("\n## ")[0]

    assert section, "README has no `## Deploy` section"
    for variable in (
        "DATABASE_URL",
        "GOOGLE_API_KEY",
        "ASKMYSTUFF_LLM=gemini",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
    ):
        assert variable in section
