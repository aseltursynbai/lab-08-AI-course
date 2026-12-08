# shoplearn — a Q-learner for the Lab 07 shop that remembers

Lab 08, Reinforcement Learning, Narxoz University.

`shoplearn` trains the tabular Q-learner of Lab 07 on the one-product shop, **saves everything it
needs to a checkpoint**, and continues in a later session exactly where it stopped: training
A days and then B more days gives the same table, bit for bit, as training A + B days at once.

## Quick start (from a fresh clone)

You need **Python 3.12** and git. Pick **one** of the two ways to install.

**With [uv](https://docs.astral.sh/uv/)** (recommended; uses the committed `uv.lock`):

```bash
git clone https://github.com/lunarakim/lab-08-AI-course-AkimL.git
cd lab-08-AI-course-AkimL
uv sync
uv run python -m shoplearn train --fee 200 --days 3000 --seed 0 --out shop.json
uv run python -m shoplearn evaluate shop.json
uv run pytest                     # the tests
```

**With pip** (uses the pinned `requirements.txt`):

```bash
git clone https://github.com/lunarakim/lab-08-AI-course-AkimL.git
cd lab-08-AI-course-AkimL
python3.12 -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m shoplearn train --fee 200 --days 3000 --seed 0 --out shop.json
python -m shoplearn evaluate shop.json
python -m pytest                  # the tests
```

`evaluate` prints one line of JSON. For the commands above it was:

```json
{"days_trained": 3000, "fee": 200, "seed": 0, "alpha": 0.5, "half_life": 50.0, "epsilon": 0.2, "score": 5432.083278649932, "optimum": 6065.478214693592, "regret": 633.39493604366, "policy": [5, 6, 0, 0, 3, 0, 0, 0, 0, 0, 0], "q_sha256": "4f2ac755e264f344c307850fb76e1e3117f0dba68d107bd7dea6d772be812180"}
```

(`score` and `optimum` may differ in the last digits on another machine, because they come from
`np.linalg.solve`; the table and `q_sha256` do not.)

## Stop and continue

```bash
uv run python -m shoplearn train --fee 200 --days 1000 --seed 0 --out shop.json
uv run python -m shoplearn train --fee 200 --days 2000 --seed 0 --resume shop.json --out shop.json
uv run python -m shoplearn evaluate shop.json   # days_trained 3000, same q_sha256 as above
```

The second command does not replay the first 1000 days; it reads them from `shop.json`.

## Commands

```
python -m shoplearn train --fee F --days N --seed S --out FILE [--resume FILE]
                          [--alpha A] [--half-life H] [--epsilon E]
python -m shoplearn evaluate FILE
python -m shoplearn compare --fee F --days N --n-seeds K
```

| argument | meaning | allowed | default |
|---|---|---|---|
| `--fee` | delivery fee (`order_fixed_cost`) | integer ≥ 0 | required |
| `--days` | days to train in this run | integer ≥ 1 | required |
| `--seed` | seed of the run | integer ≥ 0 | required |
| `--out` | checkpoint to write (may equal `--resume`) | path | required |
| `--resume` | checkpoint to continue from | path | none |
| `--alpha` | first step size | (0, 1] | 0.5 |
| `--half-life` | step-size half-life in visits | > 0, `inf` allowed | 50 |
| `--epsilon` | exploration | [0, 1] | 0.2 |
| `--n-seeds` | `compare`: seeds 0 … K−1 | integer ≥ 2 | required |

With `--resume`, `--fee` and `--seed` must match the checkpoint; `--alpha`, `--half-life` and
`--epsilon` may be left out (the saved values apply) or must match. γ = 0.95 everywhere.

`compare` prints the three routes of Lab 07 (`order-up-to sweep`, `value iteration`,
`Q-learning`) as one JSON object with the fields of `Comparison.rows()`, except the wall-clock
time, which is left out so that the same command always prints the same text.

On any error (missing or damaged checkpoint, unknown format version, bad argument, mismatched
resume) the program prints one line to standard error, exits with a non-zero code, shows no
traceback and does not write `--out`.

## Layout

```
shoplearn/
  __main__.py     python -m shoplearn
  cli.py          argument parsing, the three commands, error handling
  training.py     Settings and Trainer: the run_q_learning loop, resumable
  checkpoint.py   JSON checkpoint: format version, checksum, atomic write
  learners.py     bellman_backup, epsilon_greedy, q_update (from Lab 07)
  lab08_core.py   the supplied shop and harness, unchanged
tests/            pytest: learners, training, checkpoint, end-to-end CLI
.github/workflows/tests.yml   CI on every push (uv job and pip job)
DESIGN.md         design decisions
```

## Tests

`uv run pytest` (or `python -m pytest`) runs 83 tests in about 15 s. The most important ones:

- `test_training.py`: a fresh run gives the same table as `run_q_learning` in `lab08_core`.
- `test_checkpoint.py`: save → load → continue equals one go, for splits inside and on the
  border of a 100-day episode; resuming does not replay; damaged, truncated and unknown-version
  files are refused; a failed write leaves the old file intact.
- `test_cli.py`: the same through `python -m shoplearn` in a subprocess, plus every error case
  (exit code, message on stderr, no traceback, no `--out`).

CI runs them on every push.
