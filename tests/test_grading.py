from cascade.grading import extract_answer, is_correct


def test_answer_line_with_comma():
    assert extract_answer("steps...\nAnswer: 1,250") == 1250.0


def test_dollar_and_trailing_dot():
    assert extract_answer("Answer: $5.00.") == 5.0


def test_falls_back_to_last_number():
    assert extract_answer("so 3 then 7") == 7.0


def test_no_digits():
    assert extract_answer("no digits") is None


def test_percent():
    assert extract_answer("Answer: 12%") == 12.0


def test_negative():
    assert extract_answer("Answer: -3") == -3.0


def test_last_answer_line_wins():
    assert extract_answer("Answer: 10\nwait, recheck\nAnswer: 5") == 5.0


def test_is_correct():
    assert is_correct(5.0, 5)
    assert not is_correct(None, 5)
    assert not is_correct(0.05, 5)
