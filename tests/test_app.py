import itertools

import pytest

from app.app import MAX_TOTAL, QUESTIONS, QUICK_QUESTIONS, app, assess, quick_check


@pytest.fixture
def client():
    app.config["TESTING"] = True
    return app.test_client()


def answers_for_total(total):
    answers = []
    for _ in QUESTIONS:
        step = min(3, total)
        answers.append(step)
        total -= step
    return answers


@pytest.mark.parametrize(
    "total, severity",
    [
        (0, "Minimal"),
        (4, "Minimal"),
        (5, "Mild"),
        (9, "Mild"),
        (10, "Moderate"),
        (14, "Moderate"),
        (15, "Moderately severe"),
        (19, "Moderately severe"),
        (20, "Severe"),
        (27, "Severe"),
    ],
)
def test_severity_bands_follow_the_standard_cutoffs(total, severity):
    result = assess(answers_for_total(total))
    assert result["total"] == total
    assert result["severity"] == severity


def test_total_is_the_sum_of_the_answers(client):
    answers = [1, 2, 1, 2, 1, 1, 2, 1, 0]
    res = client.post("/assess", json={"answers": answers})
    assert res.status_code == 200
    body = res.get_json()
    assert body["total"] == sum(answers) == 11
    assert body["max_total"] == MAX_TOTAL == 27
    assert body["severity"] == "Moderate"


def test_symptoms_list_the_highest_answers_first_and_skip_zeros():
    result = assess([0, 3, 1, 0, 2, 0, 0, 0, 0])
    assert result["symptoms"] == [
        "Low mood or hopelessness: nearly every day",
        "Changes in appetite: more than half the days",
        "Sleep problems: several days",
    ]


def test_no_symptoms_when_every_answer_is_not_at_all():
    result = assess([0] * 9)
    assert result["symptoms"] == []
    assert result["severity"] == "Minimal"
    assert result["suggestions"]


@pytest.mark.parametrize("answer", [1, 2, 3])
def test_any_positive_answer_to_question_9_raises_the_safety_flag(answer):
    result = assess([0] * 8 + [answer])
    assert result["safety_concern"] is True
    assert result["severity"] == "Minimal"


def test_no_safety_flag_when_question_9_is_not_at_all():
    assert assess([3] * 8 + [0])["safety_concern"] is False


@pytest.mark.parametrize("total", [10, 15, 20])
def test_moderate_or_worse_suggests_talking_to_a_professional_first(total):
    assert "doctor" in assess(answers_for_total(total))["suggestions"][0]


@pytest.mark.parametrize(
    "payload",
    [
        None,
        {},
        {"answers": [1] * 8},
        {"answers": [1] * 10},
        {"answers": [4] + [0] * 8},
        {"answers": [-1] + [0] * 8},
        {"answers": ["1"] + [0] * 8},
        {"answers": [1.5] + [0] * 8},
        {"answers": [True] + [0] * 8},
        {"answers": "000000000"},
    ],
)
def test_invalid_input_is_rejected_with_400(client, payload):
    res = client.post("/assess", json=payload)
    assert res.status_code == 400
    assert "error" in res.get_json()


def test_a_body_that_is_not_json_is_rejected(client):
    res = client.post("/assess", data="not json", content_type="text/plain")
    assert res.status_code == 400


@pytest.mark.parametrize("answers", [[1, 2, 1, 2, 1, 1, 2, 1, 0], [0] * 8 + [2]])
def test_report_is_a_pdf(client, answers):
    res = client.post("/report", json={"answers": answers})
    assert res.status_code == 200
    assert res.mimetype == "application/pdf"
    assert res.data.startswith(b"%PDF")


def test_report_rejects_invalid_input(client):
    assert client.post("/report", json={"answers": [9] * 9}).status_code == 400


def test_quick_check_asks_questions_1_2_and_9():
    assert [index + 1 for index in QUICK_QUESTIONS] == [1, 2, 9]


def test_quick_check_stops_only_when_all_three_answers_are_not_at_all():
    for answers in itertools.product(range(4), repeat=3):
        result = quick_check(list(answers))
        assert result["can_stop"] is (answers == (0, 0, 0)), answers
        assert result["safety_concern"] is (answers[2] > 0), answers


def test_quick_check_endpoint(client):
    res = client.post("/quick-check", json={"answers": [0, 0, 0]})
    assert res.status_code == 200
    body = res.get_json()
    assert body["can_stop"] is True
    assert body["safety_concern"] is False
    assert "under 10" in body["message"]

    body = client.post("/quick-check", json={"answers": [0, 0, 1]}).get_json()
    assert body["can_stop"] is False
    assert body["safety_concern"] is True


@pytest.mark.parametrize(
    "payload",
    [{}, {"answers": [0, 0]}, {"answers": [0] * 9}, {"answers": [0, 0, 4]}, {"answers": [0, "0", 0]}],
)
def test_quick_check_rejects_invalid_input(client, payload):
    res = client.post("/quick-check", json=payload)
    assert res.status_code == 400
    assert "error" in res.get_json()


def test_page_offers_the_quick_check(client):
    html = client.get("/").get_data(as_text=True)
    assert 'id="quickToggle"' in html
    assert html.count('class="question"') == len(QUESTIONS)


def test_page_shows_the_two_week_time_frame_and_labelled_questions(client):
    html = client.get("/").get_data(as_text=True)
    assert "Over the last 2 weeks" in html
    assert html.count("<select") == len(QUESTIONS)
    assert all(f'for="q{i}"' in html for i in range(len(QUESTIONS)))
