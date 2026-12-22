# Contributing

The way from a finding to a merged pull request, in the order it is gone. How the code behaves and how code and tests
are written is not repeated here: that is in [docs/conventions.md](docs/conventions.md).

## 1. Open an issue

- **No pull request without an issue.** Every change starts as an issue that says what is wrong or missing.
- **A bug is best reported as a detailed issue, not as a pull request.** State the call, its result and the result
  expected, with the versions of Python, NumPy and Numba; where the implementations differ, show each of them. Such a
  report is worth more than a fix, because the right behaviour is often a decision that touches other functions.
- A question of behaviour is decided in its issue by the maintainer, before anything is written for it.
- An issue is for a finding that matters: a wrong result, a raw error, a missing feature, a performance problem. A
  minor remark (wording, naming, a missing test row) needs no issue: name it in the issue or pull request at hand.

## 2. Set up

```sh
git clone https://github.com/ml31415/numpy-groupies
cd numpy-groupies
pip install -e ".[dev]"     # pytest, numba, pandas, polars, numbagg, mypy, ruff, pre-commit
pre-commit install
```

The [pre-commit](https://pre-commit.com/) hooks run on every commit: ruff formats and checks the code, mypy the types,
codespell the spelling and rumdl the markdown files (lines of at most 120 characters).

## 3. Make the change

- Follow the [conventions](docs/conventions.md): the behaviour the implementations share, and how code and tests are
  written.
- One pull request is for one issue, or for a group of issues that belong together. Anything else found on the way
  becomes an issue of its own.
- A change of behaviour comes with the tests that show it, and with its line in the conventions or the
  [function reference](docs/functions.md) where it changes what they say.

## 4. AI usage

Coding assistants are common place nowadays and are welcome to be used.

- Work with a recent AI model, one of the most capable available.
- Make sure that your agent found and follows the [coding conventions](docs/conventions.md) of this project.
- Have the change reviewed by at least one other model than the one that wrote it.
- Review every line you hand in yourself, and understand it.

## 5. Run the tests

```sh
pytest numpy_groupies/tests/test_complex.py         # one file
pytest -n 0 -k "trapezoid and numba" -x             # a selection, in one process
pytest                                              # the whole suite, in parallel
```

- Before a pull request is opened, the test files the change touches have run and pass.
- The whole suite takes long, as most of its run time is compilation by Numba. It runs in the continuous integration
  on every push to a pull request: on every supported Python, in two jobs each (`-m mt` and `-m "not mt"`).
- A change to compiled code is measured against master, per implementation, for the functions it touches.

## 6. Open the pull request

- It names the issue it closes and says what changed.
- It is merged when the continuous integration passes and the run time of no function got worse by more than 5 %
  against master; a regression beyond that makes it unmergeable.
- **A pull request of a new contributor may be closed without a comment,** above all one that has no issue, solves
  what was not asked for, decides a question of behaviour by itself or comes without tests.
