# shoplearn — the learner that remembers

A command-line program that trains a Q-learning agent to run the one-product shop of
Lab 07 (`lab08_core.py`), saves everything it has learned to a checkpoint file, and can continue
training later from that file. The result is the same as one uninterrupted run, bit for bit.

```
python -m shoplearn train     --fee F --days N --seed S --out FILE [--resume FILE]
                              [--alpha A] [--half-life H] [--epsilon E]
python -m shoplearn evaluate  FILE
python -m shoplearn compare   --fee F --days N --n-seeds K
```

The discount factor is γ = 0.95 everywhere.

## Quick start (from a fresh clone)

You need Python 3.12 and Git.

```bash
git clone https://github.com/aruzhanusserbai/Lab-08-The-learner-that-remembers.git
cd Lab-08-The-learner-that-remembers
python -m venv .venv
```

Activate the environment:

- Windows (PowerShell): `.venv\Scripts\Activate.ps1`
- Linux / macOS: `source .venv/bin/activate`

Install the pinned dependencies and run the tests:

```bash
pip install -r requirements.txt
python -m pytest
```

Train for 20 000 days, continue for 30 000 more, and evaluate:

```bash
python -m shoplearn train --fee 200 --days 20000 --seed 0 --out shop.ckpt
python -m shoplearn train --fee 200 --days 30000 --seed 0 --resume shop.ckpt --out shop.ckpt
python -m shoplearn evaluate shop.ckpt
```

The last command prints one JSON object. On my machine it printed (shortened):

```json
{"days_trained": 50000, "fee": 200, "seed": 0, "score": 6006.553309045133,
 "optimum": 6065.478214693592, "regret": 58.92490564845957,
 "policy": [5, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0],
 "policy_description": "order up to 5 when stock <= 1",
 "q_sha256": "d38d8b2087c59713482254a7a1befb9d666225f46e4226e8b673c30a5455cea7"}
```

Training 50 000 days in one go (`--days 50000` without `--resume`) prints the same `q_sha256`.

Compare the three routes of Lab 07:

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

## Commands

### `train`

| argument | meaning | allowed |
|---|---|---|
| `--fee` | delivery fee (`order_fixed_cost`) | integer ≥ 0 |
| `--days` | days to train in this run | integer ≥ 1 |
| `--seed` | seed of the run | integer ≥ 0 |
| `--out` | checkpoint file to write (may be the same as `--resume`) | path |
| `--resume` | checkpoint to continue from | path |
| `--alpha` | first step size, default 0.5 | in (0, 1] |
| `--half-life` | step-size half-life in visits, default 50 | > 0, `inf` allowed |
| `--epsilon` | exploration, default 0.2 | in [0, 1] |

Without `--resume` the table equals the one `lab08_core.run_q_learning` builds for the same fee,
seed, days and settings. With `--resume`, `--fee` and `--seed` must match the file; `--alpha`,
`--half-life` and `--epsilon` may be left out (the saved values apply) and must match if given.
On success `train` prints `{"out": ..., "days_trained": ..., "q_sha256": ...}`.

### `evaluate FILE`

Prints one JSON object with `days_trained`, `fee`, `seed`, the learning settings, `score` (exact
score of the greedy policy), `optimum` (value iteration), `regret`, `policy` (order for stock
0…10), `policy_description` and `q_sha256`.

### `compare`

Runs `compare_strategies` with Q-learning for `--days` days and seeds `0 … K−1`, and prints
`fee`, `days`, `n_seeds`, `optimum` and one entry per route with `runs`, `regret_mean` and
`score_sd`.

### Errors

A wrong or missing argument, a missing, damaged or unknown-version checkpoint, or a resume whose
settings do not match the checkpoint: the program prints a one-line message on standard error,
exits with a non-zero code (2 for argument errors, 1 for the others), shows no traceback and does
not write `--out`.

## Layout

```
lab08_core.py            the supplied shop and harness (unchanged)
shoplearn/
  __main__.py            entry point for python -m shoplearn
  cli.py                 argument parsing, the three commands, error messages
  training.py            Settings, Session and the resumable training loop
  checkpoint.py          saving and loading the session (versioned JSON + checksum)
  learners.py            my Lab 07 functions: bellman_backup, epsilon_greedy, q_update
tests/
  test_learners.py       the Lab 07 self-checks
  test_training.py       loop equals run_q_learning; splitting training changes nothing
  test_checkpoint.py     save/load round trip; damaged, truncated, wrong-version files
  test_cli.py            the program run as a separate process, as the marker runs it
.github/workflows/tests.yml   CI: the tests on Ubuntu and Windows on every push
DESIGN.md                design notes
```

Checkpoint files (`*.ckpt`) and the virtual environment are ignored by Git.
