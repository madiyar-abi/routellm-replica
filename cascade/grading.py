"""Pull a numeric answer out of model text and compare it with the gold answer."""
import re

_NUM = r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+"
_ANSWER_LINE = re.compile(r"answer\s*[:：]\s*(.*)", re.IGNORECASE)


def _to_float(token: str) -> float:
    return float(token.replace(",", ""))


def extract_answer(text: str) -> float | None:
    """The number on the last 'Answer:' line; otherwise the last number in the text."""
    lines = _ANSWER_LINE.findall(text)
    for line in reversed(lines):
        nums = re.findall(_NUM, line)
        if nums:
            return _to_float(nums[0])
    nums = re.findall(_NUM, text)
    return _to_float(nums[-1]) if nums else None


def is_correct(pred: float | None, gold: float) -> bool:
    return pred is not None and abs(pred - float(gold)) < 1e-6
