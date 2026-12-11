# shoplearn: the shop learner that remembers

[![tests](https://github.com/aseltursynbai/lab-08-AI-course/actions/workflows/tests.yml/badge.svg)](https://github.com/aseltursynbai/lab-08-AI-course/actions/workflows/tests.yml)

Lab 08 for the Reinforcement Learning course at Narxoz University. `shoplearn` converts my Lab 07 Q-learning store agent into a standalone CLI application. It executes training, stores a checkpoint, and resumes in a subsequent run from the **exact** point where it paused: running for A days followed by B additional days yields a bit-identical table to a single continuous run of A + B days, without re-simulating prior days.

The store environment (`lab08_core.py`) is provided by the instructor and kept unmodified. My implementation resides in the `shoplearn/` package, encompassing the three core functions from Lab 07, checkpoint persistence, the resumable training loop, and the CLI interface.
## Install (Python 3.12)

From a fresh clone, in the repository root:

```
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` pins `numpy==2.5.3` and `pytest==9.1.1`. Nothing else is needed (no GPU, no API key).

## Run the tests

```
python -m pytest
```

The same command runs in GitHub Actions on every push (`.github/workflows/tests.yml`).

## Use

All commands are run from the repository root. The discount factor is 0.95 everywhere.

### 1. Train and save

```
python -m shoplearn train --fee 200 --days 1000 --seed 1 --out run.ckpt
```

| argument | meaning | allowed |
|---|---|---|
| `--fee` | delivery fee (`order_fixed_cost`) | integer >= 0 |
| `--days` | days to train in this run | integer >= 1 |
| `--seed` | seed of the run | integer >= 0 |
| `--out` | checkpoint file to write | a path |
| `--resume` | checkpoint file to continue from | an existing checkpoint |
| `--alpha` | first step size (default 0.5) | in (0, 1] |
| `--half-life` | step-size half-life in visits (default 50) | > 0, `inf` allowed |
| `--epsilon` | exploration (default 0.2) | in [0, 1] |

### 2. Continue in a later session

```
python -m shoplearn train --fee 200 --days 2000 --seed 1 --resume run.ckpt --out run.ckpt
```

`--fee` and `--seed` must be given and must match the file. `--alpha`, `--half-life` and `--epsilon`
are optional when resuming (the saved values are used); if given, they must match. `--out` may be the
same file as `--resume`. The two commands above give the same table as

```
python -m shoplearn train --fee 200 --days 3000 --seed 1 --out whole.ckpt
```

### 3. Evaluate

```
python -m shoplearn evaluate run.ckpt
```

prints one JSON object. For the 3000 days trained above it printed:

```
{"days_trained": 3000, "fee": 200, "seed": 1, "score": 5317.837876702041, "optimum": 6065.478214693592, "regret": 747.640337991551, "policy": [3, 4, 0, 0, 0, 0, 1, 0, 0, 0, 0], "q_sha256": "7ba4d3f10e3250808d26b1323c509b17a1c73004ff97d697396378ea142c11fb"}
```

`score` is the exact discounted return of the greedy policy of the table (ties go to the smaller order),
`optimum` is the score of value iteration run with my `bellman_backup`, `regret` is their difference,
`policy[i]` is the order for stock `i`, and `q_sha256` is the SHA-256 of the 11 x 11 table as
little-endian float64 (`-inf` for orders that do not fit). `run.ckpt` and `whole.ckpt` above give the
same `q_sha256`.

### 4. Compare the three routes of Lab 07

```
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

runs the order-up-to sweep, value iteration and Q-learning (Q-learning for `--days` days, seeds
`0 .. n-seeds-1`, `n-seeds >= 2`) and prints one JSON object with one entry per route.

### When something is wrong

A missing or damaged checkpoint (a truncated or changed file too), a checkpoint of another format
version, a missing or out-of-range argument, and a resume that does not match the file all end with a
one-line message on standard error, a non-zero exit code (1 for a file problem, 2 for arguments) and no
traceback. `--out` is not written in these cases. For example:

```
$ python -m shoplearn train --fee 100 --days 5 --seed 1 --out x.ckpt --resume run.ckpt
shoplearn: error: --fee 100 does not match the checkpoint (200)
```

## The checkpoint

A JSON file (`format`, `version`, `checksum`, `body`). The body holds the settings, the days trained,
the table Q and the visit counts (as base64 of raw float64 bytes, so every bit survives), the state of
the shop (stock, day of the episode, demand generator) and the state of the exploration generator. The
checksum is the SHA-256 of the body. Checkpoint files are not committed (`*.ckpt` is ignored). See
`DESIGN.md` for why.

## Layout

```
lab08_core.py        the shop and the three routes (supplied, unchanged)
shoplearn/learners.py    my bellman_backup, epsilon_greedy, q_update
shoplearn/checkpoint.py  the file format: save, load, checks
shoplearn/trainer.py     the resumable Q-learning loop
shoplearn/cli.py         train, evaluate, compare, error messages
tests/                   pytest tests (resume, checkpoint damage, command line)
.github/workflows/       CI: the tests on every push
DESIGN.md                design notes and the AI-use declaration
```
