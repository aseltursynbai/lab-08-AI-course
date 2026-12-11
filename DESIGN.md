# Design notes

## 1.     What the program saves and calculates again

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Fee, seed, alpha, half-life, epsilon | Saved | They define the run; a resume must use the same ones, so they are checked against the file. |
| Days trained so far | Saved | `evaluate` reports the total over all sessions. |
| Table Q (11 x 11, `-inf` for orders that do not fit) | Saved, as raw float64 bytes | It is the result. Text digits could round it and JSON cannot hold `-inf`; bytes keep every bit. |
| Visit counts of each (state, action) pair | Saved | They set the step size `alpha / (1 + n / half-life)` of the next update; without them a resumed run would use other steps. |
| Shop state: stock, day of the 100-day episode, demand generator | Saved (`InventoryEnv.get_state`) | The next day's demand and the next episode boundary depend on them. |
| State of the exploration generator | Saved | The next epsilon-greedy draw depends on it. |
| Shop parameters (prices, demand distribution, 100-day horizon) | Recomputed from the fee | They are fixed by `lab08_core.py`; only the fee varies. |
| Legality mask, transition model P and R | Recomputed | Cheap, and fully determined by the fee. |
| Greedy policy, score, optimum, regret, `q_sha256` | Recomputed by `evaluate` | They follow from Q and the fee; saving them would add numbers that could disagree with Q. |

The program operates deterministically, which means I could store only the fee, the seed and the number of days, then replay the training process at the beginning of each session. However, I decided not to use this approach for three reasons. First, replaying requires more time with every new session (all days from previous sessions would have to be repeated before training one additional day), which contradicts the assignment’s idea of not remembering. Second, replay stability depends on the code and library used to produce it: changing the learner, numpy’s random stream or a default setting could silently cause a resumed run to produce different results. In comparison, the saved state preserves the actual progress. Finally, storing the state makes it possible to verify the process through testing: a test counts the shop’s step calls during resume and expects zero calls for loading and exactly N calls for N additional training days.

## 2. Tools and storage

    Checkpoint format: JSON with base64 arrays and a checksum. Another option considered was NumPy’s .npz (or pickle). .npz is effective for storing arrays, but it cannot preserve generator states, which are Python integers of up to 128 bits. This would require an additional file or another encoding method. On the other hand, pickle can execute code during loading, which makes it unsuitable for files received from unknown sources. JSON is readable, supports an explicit version, and the checksum helps identify whether a file has been damaged.
* Command line library: argparse. Other options considered were click and typer. Since argparse is part of the standard library, no extra package needs to be installed or pinned. I created small type functions that provide separate messages for range errors and modified its error method to display each problem on a single line.
* Test tool: pytest. An alternative is unittest. pytest provides parametrize (which allows the same test to be performed with different day splits, invalid arguments and truncation points), as well as tmp_path and monkeypatch, while supporting simple assert statements.
* Dependency pinning: requirements.txt with == versions. Another possibility is uv with uv.lock. Both approaches are acceptable; the regular requirements file only needs pip, which is included with every Python 3.12 installation. I specified the two package versions used to run my tests.
* CI: GitHub Actions. The alternative would be to run the tests manually. The workflow installs the pinned requirements on Python 3.12 and executes python -m pytest after every push. This ensures that any change affecting the resume functionality is detected in the commit where the problem was introduced.
## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint missing | One-line message, exit 1, `--out` not written | `test_resume_from_a_missing_file`, `test_evaluate_refuses_a_missing_or_damaged_file` |
| Checkpoint empty, garbage, a folder | Same | `test_evaluate_refuses_a_missing_or_damaged_file`, `test_empty_and_garbage_files` |
| Checkpoint truncated or changed | The checksum or the JSON check fails: same message | `test_every_truncation_is_refused`, `test_random_changes_are_refused`, `test_resume_from_a_cut_file_changes_nothing` |
| Another format version | Refused, the message names the version | `test_a_file_of_another_format_version_is_refused` |
| Valid checksum but impossible contents (fee -1, alpha 2, wrong table size, shop state outside the shelf) | Refused | `test_wrong_contents_with_a_correct_checksum_are_refused` |
| Argument missing or outside its range (`--days 0`, `--alpha 1.5`, `--half-life nan`, ...) | One-line message, exit 2, `--out` not written | `test_a_value_outside_the_allowed_range_is_refused`, `test_a_missing_argument_is_refused`, `test_compare_refuses_bad_arguments` |
| Resume with another fee, seed, alpha, half-life or epsilon | "does not match the checkpoint", exit 2, `--out` not written | `test_a_resume_that_does_not_match_the_checkpoint_is_refused` |
| Output path that cannot be written | One-line message, exit 1 | `test_an_unwritable_output_path_is_an_error_not_a_traceback` |
| Write interrupted | The file is written to a temporary name and then renamed, so `--out` is the old file or the whole new one | `test_save_leaves_no_temporary_file_and_replaces_the_old_one` |

## An unhandled failure: if someone modifies a checkpoint and recalculates its checksum (for instance, changes one value in Q and generates a new SHA-256), the resulting file will pass all validation checks, and the program will continue training using the modified table. The checksum detects accidental changes, but it cannot protect against intentional tampering. Preventing this would require a digital signature with a secret key available only to the program. However, a program running on another person's computer cannot securely store such a key. Another possible situation is when two processes attempt to write to the same --out file simultaneously. Although the rename operation is atomic, the result of one process may be overwritten. Avoiding this would require implementing a lock file.

## 4. AI-use declaration

I used Claude (Anthropic's AI assistant) while completing this lab. It generated the initial version of the code in shoplearn/ (checkpoint.py, trainer.py, cli.py, __main__.py), all the tests in tests/, as well as .github/workflows/tests.yml, requirements.txt, pytest.ini, and the first versions of DESIGN.md and README.md. The three functions in shoplearn/learners.py are taken from my Lab 07, which I also completed with Claude's assistance (declared there). The provided lab08_core.py remains unchanged. I reviewed the code and tests and understand the purpose of each component: why the checkpoint must store the visit counts, the shop state and both generators; why an identical table after resuming confirms that no previous training was repeated (the counting test); and why --out is updated by renaming a temporary file. Claude executed the tests in its workspace, and GitHub Actions runs them again after every push. The results included in the README are the values printed by the program in that workspace.
