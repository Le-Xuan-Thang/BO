"""
Tiny helper for the "✍️ Your turn" exercises in the notebooks.

Usage in a notebook:

    from checker import check

    check("Your turn 1", my_answer, [
        (lambda: <condition that must be True>, "hint shown if it is False"),
        ...
    ])

It prints one line:
    ⏳  not done yet   (the answer still contains the placeholder ...)
    ❌  + the hint of the first test that fails
    ✅  correct
"""


def _is_placeholder(answer):
    if answer is ...:
        return True
    if isinstance(answer, tuple):
        return any(a is ... for a in answer)
    return False


def check(name, answer, tests, pending=None):
    """
    name    : title of the exercise, e.g. "Your turn 1"
    answer  : the learner's variable(s); a tuple if there are several
    tests   : list of (test, hint). test() must return True when correct.
    pending : optional test() that returns True while the exercise is untouched
    """
    if _is_placeholder(answer) or (pending is not None and pending()):
        print(f"⏳ {name}: not done yet. Replace the ... with your code, run it, then run this cell again.")
        return False

    for test, hint in tests:
        try:
            ok = bool(test())
        except Exception as err:  # wrong shape, wrong type, ...
            ok = False
            hint = f"{hint}\n   (Python said: {type(err).__name__}: {err})"
        if not ok:
            print(f"❌ {name}: not yet. Hint: {hint}")
            return False

    print(f"✅ {name}: correct! Well done.")
    return True
