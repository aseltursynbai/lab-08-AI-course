# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Fee, seed, alpha, half-life, epsilon | Saved | They define the run; a resume is checked against them, and `evaluate` reports fee and seed. |
| Q table (legal entries) | Saved | It is what was learned. Floats are written with Python's shortest round-trip repr, so they come back bit for bit. |
| Q on orders that do not fit (`-inf`) | Recomputed from the legality mask (`null` in the file) | `-inf` is not valid JSON; the mask says exactly where it belongs. |
| Visit count of every (state, action) pair | Saved | It sets the step size `alpha / (1 + n / half_life)`. Without it the next update would use the wrong step. |
| Agent's generator state (`bit_generator.state`) | Saved | Exploration draws must continue the same stream, not start a new one. |
| Shop: stock, day of the 100-day episode, demand generator state (`InventoryEnv.get_state()`) | Saved | The next demand draw and the episode cut-off depend on them. The agent's current state *is* the shop's stock, so it is not stored twice. |
| Days trained over all sessions | Saved | `evaluate` reports it; it cannot be inferred from the rest. |
| Legality mask, `ShopParams` | Recomputed from the fee | They follow from the settings. |
| Greedy policy, score, optimum, regret, `q_sha256` | Recomputed by `evaluate` | They follow from Q and the fee; storing them would only let them go stale. |
| Format name, version, SHA-256 of the body | Saved | To refuse files that are not ours, are of an unknown version, or were damaged. |

**Why not save only fee, seed and days and replay?** Replaying works only as long as every piece
of code in the loop stays exactly the same: one change to `epsilon_greedy` (for example, a
different way of drawing the random order), to a default, or to numpy's random stream, and the
replay quietly produces a different table from the one the user trained. Then the checkpoint
would no longer *remember* anything; it would only be a recipe. Replaying also costs time in
proportion to all the days ever trained: on this machine 50 000 days took 1–2 s, so the cost
grows with every session, while loading the checkpoint (2.7 KB) takes under 1 ms however long it trained.
The assignment also forbids replaying earlier days on resume; `test_resume_does_not_replay`
counts the shop's `step` calls to check it.

## 2. Tools and storage

- **Checkpoint format: JSON** (one file, format version 1, SHA-256 of the body, atomic write
  via a temporary file and `os.replace`). Considered: `np.savez` (.npz). JSON was chosen because
  it is readable and diffable, needs nothing but the standard library, and both
  `InventoryEnv.get_state()` and numpy's `bit_generator.state` are already plain dicts that JSON
  can write. Floats round-trip exactly. `.npz` would hold arrays well, but the generator states
  are nested dicts with 128-bit integers that it would need pickling for, and loading pickles
  from a file is unsafe.
- **Command line library: argparse** (standard library). Considered: Click / Typer. argparse
  needs no extra dependency, has sub-commands and `type=` functions in which each range check
  lives; `error()` is overridden so a bad argument gives one line instead of the full usage block.
- **Test tool: pytest**. Considered: `unittest`. pytest's `parametrize` makes it cheap to run
  the A + B = A then B check for many splits and every error case, and `tmp_path` gives each test
  its own folder for checkpoint files.
- **Dependency pinning: uv** with a committed `uv.lock`, plus an exported `requirements.txt`
  with exact `==` versions and `-e .`. Considered: pip-tools. uv resolves and installs in one
  step and pins Python 3.12 (`.python-version`, `requires-python`). The `requirements.txt` is
  there for users without uv; CI installs from both, so neither can silently break.
- **CI: GitHub Actions**, `.github/workflows/tests.yml`, on every push and pull request. Two jobs
  on Python 3.12: `uv sync --locked` + `pytest` + the README commands, and a fresh venv with
  `pip install -r requirements.txt` + `pytest`. Considered: running only the uv job; the second
  job checks the other install route the assignment allows.

## 3. Failure behaviour

All of these end with a one-line message on standard error, a non-zero exit code (2 for
argparse errors, 1 otherwise), no traceback and no `--out` written.

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint missing | "checkpoint X does not exist" | `test_checkpoint.py::test_missing_file`, `test_cli.py::test_bad_checkpoint` |
| Checkpoint truncated or not JSON | "damaged or truncated (not valid JSON)" | `test_truncated_file`, `test_cli.py::test_truncated_checkpoint`, `test_bad_checkpoint` |
| Checkpoint edited (valid JSON, wrong content) | Checksum mismatch: "damaged" | `test_edited_value_is_caught_by_checksum` |
| Body inconsistent but checksum recomputed (wrong shape, value on an illegal order, negative count, bad generator state, …) | "checkpoint is damaged: …" | `test_inconsistent_body_with_valid_checksum` |
| Unknown format version or not our file | "format version N is not supported" / "not a shoplearn checkpoint" | `test_unknown_version`, `test_not_a_checkpoint`, `test_cli.py::test_unknown_format_version` |
| Argument missing or outside its range (incl. `nan`, `-inf`) | argparse error naming the argument and the allowed range | `test_cli.py::test_bad_arguments` (18 cases) |
| Resume with a different fee, seed, alpha, half-life or epsilon | Lists every mismatch, e.g. "--fee 201 but the checkpoint has 200" | `test_cli.py::test_resume_mismatch`, `test_failed_resume_leaves_shared_out_untouched` |
| `--out` in a folder that does not exist | OS error message | `test_cli.py::test_out_in_missing_directory` |
| Crash or error while writing | Temporary file removed, old checkpoint left intact | `test_failed_save_keeps_old_file` |

**Not handled: two processes writing the same `--out` at once.** Each write is atomic, so the
file is never half-written, but the last one to finish wins and the other run's days are lost
without a warning. Handling it would take a lock file next to the checkpoint (for example with
`fcntl.flock` / `msvcrt.locking`), or a generation counter in the file that `save` compares with
the one read at `--resume` time, refusing to overwrite a newer checkpoint.

A related limit: `score` and `optimum` go through `np.linalg.solve` in `lab08_core.py`, whose last
digits depend on the BLAS kernel of the machine (seen here: `5289.435260681757` vs
`…753` for fee 300 with a different `OPENBLAS_CORETYPE`). The table and `q_sha256` are computed
without BLAS and are identical everywhere; the tests compare `score`/`optimum` to 1e-9.

## 4. AI-use declaration

**Tool:** Claude (Anthropic), used as a coding agent.

**What it did:** it wrote the code, tests, CI workflow, `README.md` and this `DESIGN.md` from the
assignment text and `lab08_core.py`, and made the commits in this history.

**What is mine from Lab 07:** `shoplearn/learners.py` (`bellman_backup`, `epsilon_greedy`,
`q_update`) is copied unchanged from my Lab 07 notebook. An earlier commit used a version the agent
had written; it was replaced by mine. Both give the same table for the same seed.

**What I did:** gave it the assignment, `lab08_core.py` and the DESIGN template, reviewed the code,
ran the program and the tests myself, and checked that every number here is one the program
printed. I can explain every part of the repository.
