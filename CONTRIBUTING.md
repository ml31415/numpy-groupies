# Contributing

How a finding becomes an issue and an issue a merged pull request. The conventions of the package - what every
implementation returns or refuses, the decisions behind that, and how code and tests are written - are in
[docs/conventions.md](docs/conventions.md). Read them before writing code.

## Report a finding as an issue

- **A bug is best reported as a detailed issue, not as a pull request.** State the call, the result and the result
  expected, with the versions of Python, NumPy and Numba; where the implementations differ, show each of them. A report
  like that is worth more than a fix, because the right behaviour is often a decision that touches other functions.
- A question of behaviour is decided in its issue by the maintainer, before anything is written for it.
- A small finding without an issue of its own goes into the collecting issue of the repository.

## Pull requests

- **No pull request without an issue.** The pull request names the issue it closes; the issue says what is wrong and
  what was decided. A pull request without one may be closed.
- **A pull request of a new contributor may be closed without a comment,** above all one that solves what was not
  asked for, decides a question of behaviour by itself or comes without tests. Opening an issue first avoids that.
- One issue or one group of related issues per pull request, with the tests that show the change.
- The continuous integration has to pass. It runs the whole suite on every supported Python, in two jobs each
  (`-m mt` and `-m "not mt"`).
- Run time must not get worse by more than 5 %, measured against master; see
  [the conventions](docs/conventions.md#for-contributors) for this and for names, docstrings and tests.

## Setup

```sh
git clone https://github.com/ml31415/numpy-groupies
cd numpy-groupies
pip install -e ".[dev]"     # pytest, numba, pandas, polars, numbagg, mypy, ruff, pre-commit
pre-commit install
```

The [pre-commit](https://pre-commit.com/) hooks format and check the code (ruff, mypy, codespell) and the layout of
the markdown files (rumdl, lines of at most 120 characters).

## Tests

```sh
pytest                                              # the whole suite, in parallel
pytest numpy_groupies/tests/test_complex.py         # one file
pytest -n 0 -k "trapezoid and numba" -x             # a selection, in one process
```

Most of the run time of the suite is compilation by Numba, so a whole run takes long: run the files a change touches
and leave the whole suite to the continuous integration.
