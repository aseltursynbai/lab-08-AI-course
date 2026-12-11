# Design notes

## 1. What the program stores, and what it recalculates

| Information | Saved in the checkpoint, or recalculated? | Why |
|---|---|---|
| Fee, seed, alpha, half-life, epsilon | Saved | They determine the run; a resume must use the same values, so they are verified against the file. |
| Days trained so far | Saved | evaluate reports the overall total across all sessions. |
| Table Q (11 x 11, -inf for orders that do not fit) | Saved, as raw float64 bytes | It is the result. Text digits might round it, and JSON cannot store -inf; bytes preserve every bit. |
| Visit counts of each (state, action) pair | Saved | They determine the step size alpha / (1 + n / half-life) of the next update; without them, a resumed run would use different steps. |
| Shop state: stock, day of the 100-day episode, demand generator | Saved (InventoryEnv.get_state) | The next day's demand and the next episode boundary depend on these values. |
| State of the exploration generator | Saved | The next epsilon-greedy draw depends on it. |
| Shop parameters (prices, demand distribution, 100-day horizon) | Recalculated from the fee | They are fixed by lab08_core.py; only the fee changes. |
| Legality mask, transition model P and R | Recalculated | They are inexpensive to calculate and fully determined by the fee. |
| Greedy policy, score, optimum, regret, q_sha256 | Recalculated by evaluate | They are derived from Q and the fee; saving them would add values that could differ from Q. |

The program is deterministic, so I could store only the fee, the seed and the number of days, and replay them at the beginning of every session. I chose not to do this for three reasons. Replaying takes time that increases with every session (the days from all previous sessions are repeated before training one new day), which is what the assignment describes as not remembering. A replay is also only as reliable as the code and library that generated it: a change in the learner, numpy's random stream or a default setting could silently turn a resumed run into a different run, whereas the saved state preserves the actual state. Finally, a stored state can be verified through a test: one test counts the shop's step calls on resume and expects zero for loading and exactly N for N new days.

## 2. Tools and storage

- Checkpoint format: JSON with base64 arrays and a checksum. Alternative considered: NumPy's .npz (or pickle). .npz handles arrays well but does not store generator states, which are Python integers up to 128 bits, so it would require an additional file or another encoding; pickle can execute code when loaded, which is unsuitable for a file that someone else may provide. JSON is readable, includes an explicit version, and the checksum helps identify a damaged file.
- Command line library: argparse. Alternative: click or typer. argparse is included in the standard library, so there is nothing extra to install or pin; I created small type functions that provide a separate message for each range error, and modified its error method so that an issue appears on one line.
- Test tool: pytest. Alternative: unittest. pytest provides parametrize (the same test for multiple day splits, different invalid arguments and various truncation points), tmp_path and monkeypatch, along with simple assert statements.
- Dependency pinning: requirements.txt with == versions. Alternative: uv with uv.lock. Both options are acceptable; the plain file only requires pip, which comes with every Python 3.12 installation. I pinned the two versions used when running my tests.
- CI: GitHub Actions. Alternative: executing the tests manually only. The workflow installs the pinned requirements on Python 3.12 and runs python -m pytest on every push, so any change that breaks the resume functionality is detected in the commit that introduced it.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint missing | One-line error message, exit 1, --out is not written | test_resume_from_a_missing_file, test_evaluate_refuses_a_missing_or_damaged_file |
| Checkpoint empty, garbage, a folder | Same behaviour | test_evaluate_refuses_a_missing_or_damaged_file, test_empty_and_garbage_files |
| Checkpoint truncated or changed | The checksum or JSON validation fails: same message | test_every_truncation_is_refused, test_random_changes_are_refused, test_resume_from_a_cut_file_changes_nothing |
| Another format version | Rejected, the message specifies the version | test_a_file_of_another_format_version_is_refused |
| Valid checksum but impossible contents (fee -1, alpha 2, wrong table size, shop state outside the shelf) | Rejected | test_wrong_contents_with_a_correct_checksum_are_refused |
| Argument missing or outside its range (--days 0, --alpha 1.5, --half-life nan, ...) | One-line error message, exit 2, --out is not written | test_a_value_outside_the_allowed_range_is_refused, test_a_missing_argument_is_refused, test_compare_refuses_bad_arguments |
| Resume with another fee, seed, alpha, half-life or epsilon | "does not match the checkpoint", exit 2, --out is not written | test_a_resume_that_does_not_match_the_checkpoint_is_refused |
| Output path that cannot be written | One-line error message, exit 1 | test_an_unwritable_output_path_is_an_error_not_a_traceback |
| Write interrupted | The file is first saved under a temporary name and then renamed, so --out contains either the old file or the complete new one | test_save_leaves_no_temporary_file_and_replaces_the_old_one |

A failure that is not handled: a person who modifies a checkpoint and then recalculates its checksum (for example, changes one entry of Q and generates a new SHA-256) creates a file that passes every validation check, and the program will resume using the modified table. The checksum detects accidental changes, not intentional forgery. Preventing this would require a signature with a secret key held only by the program, which cannot be kept secure by a program running on someone else's computer. Another case is when two processes write to the same --out simultaneously; the rename operation is atomic, but the result of one run will be lost, and preventing this would require a lock file.

## 4. AI-use declaration

I used Claude (Anthropic's AI assistant) for this lab. It generated the initial version of the code in shoplearn/ (checkpoint.py, trainer.py, cli.py, __main__.py), all the tests in tests/, .github/workflows/tests.yml, requirements.txt, pytest.ini, and this DESIGN.md and README.md. The three functions in shoplearn/learners.py are taken from my Lab 07, which I also completed with Claude's assistance (declared there). The provided lab08_core.py remains unchanged. I reviewed the code and tests, and I understand what each part does: why the checkpoint must contain the visit counts, the shop state and both generators, why an identical table after a resume demonstrates that nothing was replayed (the counting test), and why --out is saved by renaming a temporary file. Claude ran the tests in its workspace, and GitHub Actions runs them again on every push; the values in the README are the ones printed by the program in that workspace.
