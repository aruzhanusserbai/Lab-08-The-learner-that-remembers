# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Fee, seed | Saved | They define the run; a resume checks them against the command line. |
| α, half-life, ε | Saved | A resume may leave them out, so the file must know them; if given they are checked. |
| Days trained so far | Saved | `evaluate` reports the total over all sessions. |
| Q table (11 × 11) | Saved, every float exact | It is what was learned, and the result must match bit for bit. |
| Visit count of every (stock, order) pair | Saved | The step size of the next update is `α / (1 + visits / half-life)`; without it the steps would restart large. |
| Shop: stock on the shelf, day of the 100-day episode, demand generator state | Saved (`InventoryEnv.get_state`) | The next day's demand and the end of the episode depend on them. The stock is also the state the agent acts in next. |
| Agent's exploration generator state | Saved | `epsilon_greedy` draws from it; a fresh generator would explore differently. |
| Format name, version, SHA-256 of the contents | Saved | To refuse files that are not checkpoints, of another version, cut short or edited. |
| Shop parameters other than the fee, legal-order mask | Recomputed | They follow from the fee and the defaults in `lab08_core`. |
| Greedy policy, score, optimum (value iteration), regret | Recomputed by `evaluate` | They follow from the table and the fee; value iteration takes well under a second. |
| `q_sha256` | Recomputed | It is a function of the table. |

**Why not save only fee, seed and days and replay them?** The program is deterministic, so
replaying would give the same table. But every resume would redo every earlier day: after k
sessions of N days the last session costs k·N days of work instead of N, and the total grows as
k². Here 50 000 days took about 1.4 s (`time python -m shoplearn train --fee 200 --days 50000
--seed 0 ...`), so the shop is cheap, but a learner in a real environment cannot replay its past
at all: the past is gone. Replaying also breaks easily: any change in numpy's random streams,
in `lab08_core`, in my learners, or in the settings between sessions would silently give a
different table that still looks valid. A saved state keeps what was actually learned. The test
`test_resume_does_not_replay_earlier_days` counts the shop days a resume runs.

## 2. Tools and storage

- **Checkpoint format — JSON** (with version, checksum, `null` for −∞). Alternative: NumPy
  `.npz` or `pickle`. JSON is readable in an editor, `InventoryEnv.get_state` is already JSON-ready,
  and Python writes floats with `repr`, which reads back to the same bits, so nothing is lost.
  `pickle` can run code when it loads a file and breaks across versions; `.npz` cannot hold the
  generator states without extra encoding. The file is written to `*.tmp` and then renamed with
  `os.replace`, so a crash never leaves half a checkpoint.
- **Command line library — `argparse`** (standard library). Alternative: `click` or `typer`.
  `argparse` has subcommands, required options and type functions that reject bad values with a
  clean message and exit code 2, and it adds no dependency.
- **Test tool — `pytest`**. Alternative: `unittest`. `pytest` has plain `assert`,
  `parametrize` (many bad arguments in one test), `tmp_path` for checkpoint files and
  `monkeypatch` (used to count the days a resume runs).
- **Dependency pinning — `requirements.txt` with exact `==` versions** for numpy, pytest and
  pytest's own dependencies. Alternative: `uv` with `uv.lock`. pip comes with Python, so a stranger
  needs nothing extra; the package runs from the repository root, so no `-e .` is needed. numpy is
  pinned exactly because the random streams the bit-for-bit result depends on come from it.
- **CI — GitHub Actions**. Alternative: GitLab CI. The repository is on GitHub, so Actions needs no
  extra account. The workflow runs the tests on Ubuntu and Windows (the same table on both
  shows the result does not depend on the machine) and then runs the README commands.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Missing required argument (`--fee`, `--days`, `--seed`, `--out`, `--n-seeds`) | Usage line and message on stderr, exit 2, no `--out` | `test_bad_train_arguments`, `test_missing_out_argument`, `test_bad_compare_arguments` |
| Argument out of range or not a number (fee < 0, days < 1, α ∉ (0, 1], half-life ≤ 0, ε ∉ [0, 1], K < 2, `nan`) | Same: exit 2, no `--out` | `test_bad_train_arguments`, `test_bad_compare_arguments` |
| Checkpoint does not exist | "does not exist", exit 1, no `--out` | `test_missing_file`, `test_bad_checkpoint_for_evaluate_and_resume[missing]` |
| Checkpoint truncated, empty or not JSON | "damaged", exit 1 | `test_truncated_file`, `test_bad_checkpoint_for_evaluate_and_resume[truncated/one_byte_short/empty/garbage]` |
| Checkpoint edited by hand | Checksum does not match → "damaged", exit 1 | `test_edited_value_fails_checksum`, `...[edited]` |
| Valid checksum but impossible content (value on an order that does not fit, wrong shape, visits ≠ days) | "damaged", exit 1 | `test_consistent_checksum_but_nonsense_inside` |
| Other format version | "has format version 2; this program reads version 1 only", exit 1 | `test_unknown_version`, `...[version]` |
| Resume with different fee, seed, α, half-life or ε | "resume does not match", exit 1, the old file is untouched (also when `--out` is the same file) | `test_resume_mismatch`, `test_resume_mismatch_does_not_touch_out_when_it_is_the_same_file` |
| `--out` cannot be written (folder missing) | Message, exit 1, no partial file | `test_failed_save_leaves_no_file` |

**Not handled: interrupting a long run.** If training is stopped with Ctrl+C, or the computer
shuts down, the days of that session are lost (the previous checkpoint is still intact, because it
is only replaced at the end) and Python prints a `KeyboardInterrupt` traceback. Handling it would
take catching the interrupt and saving the session after the last completed day, or saving every
few thousand days during a long run. Two programs writing the same checkpoint at once are not
handled either; that would need a lock file.

## 4. AI-use declaration

I used **Claude Code** (Anthropic, model Claude Opus 5.5) in the Claude desktop app as a coding
agent.

- `shoplearn/learners.py`: the three functions are mine from Lab 07; Claude only put them in the
  module and added type hints.
- Claude wrote, with me reviewing: `shoplearn/training.py`, `shoplearn/checkpoint.py`,
  `shoplearn/cli.py`, `shoplearn/__main__.py`, all files in `tests/`, `.github/workflows/tests.yml`,
  `requirements.txt`, `pyproject.toml`, the additions to `.gitignore`, and first drafts of
  `README.md` and this file.
- Claude also helped me set up PyCharm and the Python interpreter.
- `lab08_core.py` is the supplied file, unchanged.

Every number in `README.md` and in this file was printed by my program on my machine. I have read
every line and can explain it.
