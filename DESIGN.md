# shoplearn: a shop learner with memory

tests

Lab 08 for the Reinforcement Learning course at Narxoz University. shoplearn is a command-line version of the Q-learning shop learner developed in Lab 07. The program performs training, stores its progress in a checkpoint, and allows training to continue in a future session from the exact point where it ended. This means that training for A days followed by another B days produces exactly the same Q-table, bit by bit, as training for A + B days in a single run. Previously completed days are not repeated.

The shop implementation (lab08_core.py) is provided by the instructor and remains unchanged. All additional code is located in the shoplearn/ package. It contains the three Lab 07 functions, checkpoint management, the training process with resume support, and the command-line interface.

## Installation (Python 3.12)

After cloning the repository, open its root directory and create a virtual environment:

python3.12 -m venv .venv source .venv/bin/activate          # Windows: .venv\Scripts\activate pip install -r requirements.txt

The requirements.txt file specifies numpy==2.5.3 and pytest==9.1.1. No additional tools are required, including a GPU or an API key.

## Running the tests

To execute the test suite, use:

python -m pytest

GitHub Actions automatically executes the same command whenever a new push is made (.github/workflows/tests.yml).

## Usage

Run all commands from the repository's root directory. The discount factor is consistently set to 0.95.

### 1. Start training and create a checkpoint

python -m shoplearn train --fee 200 --days 1000 --seed 1 --out run.ckpt

| argument | description | allowed values |
|---|---|---|
| --fee | delivery fee (order_fixed_cost) | integer >= 0 |
| --days | number of training days in the current run | integer >= 1 |
| --seed | random seed used for the run | integer >= 0 |
| --out | destination for the checkpoint file | a path |
| --resume | checkpoint used to restore previous training | an existing checkpoint |
| --alpha | initial learning step size (default 0.5) | in (0, 1] |
| --half-life | number of visits for the step size to reach half its value (default 50) | > 0, inf allowed |
| --epsilon | exploration probability (default 0.2) | in [0, 1] |

### 2. Resume training in another session

python -m shoplearn train --fee 200 --days 2000 --seed 1 --resume run.ckpt --out run.ckpt

The --fee and --seed arguments are required and must have the same values as those stored in the checkpoint. When resuming, --alpha, --half-life and --epsilon can be omitted because their saved values will be restored automatically. If these arguments are provided, they must also match the checkpoint. The --out destination is allowed to be the same file specified by --resume.

The result of the two training sessions above is identical to running the entire training process at once:

python -m shoplearn train --fee 200 --days 3000 --seed 1 --out whole.ckpt

### 3. Evaluate the trained model

python -m shoplearn evaluate run.ckpt

The command returns a single JSON object. For the 3000 training days described above, the output was:

{"days_trained": 3000, "fee": 200, "seed": 1, "score": 5317.837876702041, "optimum": 6065.478214693592, "regret": 747.640337991551, "policy": [3, 4, 0, 0, 0, 0, 1, 0, 0, 0, 0], "q_sha256": "7ba4d3f10e3250808d26b1323c509b17a1c73004ff97d697396378ea142c11fb"}

The output fields have the following meanings:

- score represents the exact discounted return obtained by the greedy policy based on the Q-table. When two orders have the same value, the smaller order is selected.
- optimum is the score produced by value iteration using my bellman_backup function.
- regret shows the difference between the optimum score and the greedy policy score.
- policy[i] indicates which order is selected for a given stock level i.
- q_sha256 represents the SHA-256 hash of the 11 x 11 Q-table stored as little-endian float64 values (-inf is used for orders that exceed the available stock).

Both run.ckpt and whole.ckpt produce an identical q_sha256, confirming that the resumed training gives the same result as a single continuous run.

### 4. Compare the three Lab 07 approaches

python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3

This command evaluates three approaches: the order-up-to sweep, value iteration and Q-learning. Q-learning runs for the specified number of days (--days) using seeds from 0 to n-seeds-1. The number of seeds must be at least 2 (n-seeds >= 2). The program returns one JSON object containing a separate result for each approach.

### Handling errors

The program handles missing or corrupted checkpoints, including truncated or modified files, checkpoints with an unsupported format version, missing or invalid arguments, and resume attempts with parameters that do not match the saved checkpoint.

In these situations, it prints a single error message to standard error and exits with a non-zero status code. Exit code 1 is used for file-related problems, while exit code 2 indicates invalid arguments. No traceback is displayed, and the --out file is not modified.

Example:

$ python -m shoplearn train --fee 100 --days 5 --seed 1 --out x.ckpt --resume run.ckpt shoplearn: error: --fee 100 does not match the checkpoint (200)

## Checkpoint structure

The checkpoint is stored as a JSON file containing four main fields: format, version, checksum and body.

The body contains the training configuration, the total number of completed training days, the Q-table and visit counts. The arrays are encoded using base64 from raw float64 bytes, which ensures that all bits are preserved.

It also stores the shop state, including the current stock, the day within the episode and the demand generator state, as well as the state of the exploration generator.

The checksum is calculated using SHA-256 based on the body content. Checkpoint files are excluded from version control because *.ckpt is included in .gitignore. More details about these design decisions are available in DESIGN.md.

## Project structure

lab08_core.py             the shop and three approaches (provided, unchanged) shoplearn/learners.py     bellman_backup, epsilon_greedy, q_update shoplearn/checkpoint.py   checkpoint format: saving, loading and validation shoplearn/trainer.py      Q-learning training loop with resume support shoplearn/cli.py          train, evaluate, compare and error handling tests/                    pytest tests (resume, checkpoint integrity, command line) .github/workflows/        CI configuration: tests on every push DESIGN.md                 design explanation and AI-use declaration
