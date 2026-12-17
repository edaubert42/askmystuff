"""The rate limit of `/ask`: ten questions an hour from one client."""

from fastapi.testclient import TestClient

from api.support import FakeModel, ask, ask_auto
from askmystuff.api import ASK_LIMIT, create_app


def test_the_11th_question_in_an_hour_from_one_client_is_429(client: TestClient) -> None:
    assert ASK_LIMIT == 10
    statuses = [ask(client).status_code for _ in range(ASK_LIMIT + 1)]

    assert statuses == [200] * ASK_LIMIT + [429]


def test_the_limit_is_per_client_and_the_first_forwarded_address_is_the_client(
    client: TestClient,
) -> None:
    for _ in range(ASK_LIMIT):
        assert ask(client, **{"X-Forwarded-For": "1.1.1.1, 10.0.0.1"}).status_code == 200

    assert ask(client, **{"X-Forwarded-For": "1.1.1.1, 10.0.0.2"}).status_code == 429
    assert ask(client, **{"X-Forwarded-For": "2.2.2.2, 10.0.0.1"}).status_code == 200


def test_a_question_is_allowed_again_an_hour_later(model: FakeModel) -> None:
    now = [1000.0]
    with TestClient(create_app(clock=lambda: now[0])) as client:
        for _ in range(ASK_LIMIT):
            ask(client)
        assert ask(client).status_code == 429

        now[0] += 3601
        assert ask(client).status_code == 200


def test_a_refused_question_does_not_use_the_model_again(
    client: TestClient, model: FakeModel
) -> None:
    for _ in range(ASK_LIMIT + 1):
        ask(client)

    assert len(model.caps) == ASK_LIMIT


def test_the_limit_counts_one_question_whatever_the_number_of_model_calls(
    client: TestClient, model: FakeModel
) -> None:
    statuses = [ask_auto(client).status_code for _ in range(ASK_LIMIT + 1)]

    assert statuses == [200] * ASK_LIMIT + [429]
    assert (model.detections, len(model.caps)) == (ASK_LIMIT, ASK_LIMIT)  # 2 calls per question
