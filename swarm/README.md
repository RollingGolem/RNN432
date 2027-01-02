# RNN432 research swarm

Read the [TLDR](../research/TLDR.md) or [find an experiment](../research/evidence.md).
Reading the evidence requires no worker processes. To start five investigations on one machine, use

> Use $rnn432-conductor. Keep five independent investigations running until I stop you.
> Test why the mechanisms emerge during training, how they transfer across sizes, and what they predict under intervention.

If the client doesn't discover project skills, point it to the [conductor](../.agents/skills/rnn432-conductor/SKILL.md).
The [worker](../.agents/skills/rnn432-researcher/SKILL.md) runs one registered test. The conductor
resumes on task completions. Restart with the same prompt after a session interruption.

## What would count as understanding?

Given the task, architecture and optimizer, predict a distribution over learned algorithms.
Given only final weights, recover a computation that predicts decisions, failures and the effects of edits.
[ARC's open problem](https://www.alignment.org/blog/ambitious-mechanistic-estimation/#fn60)
permits messy internal quantities. Define each by its update rule and causal consequences.

| Claim | Evidence needed | Current reference |
|---|---|---|
| Training selects a mechanism | Before fresh runs predict which seeds or recipes change a transition, then intervene on training with matched controls. | [Observed emergence](../research/findings/training.md) |
| A state carries the computation | Derive the state and readout from weights. Substitute matched states across prefixes and predict unseen continuations, including failures. | [Core and satellites](../research/findings/circuit.md) |
| The mechanism generalizes | Check exact small cases, unsuccessful seeds, equivalent neuron rescalings and permutations, then the distributed models. Separate width from length. | [All 180 checkpoints](../research/findings/sizes.md) |
| The state is causally used | Predict signed effects of new edits and targeted rescues. Include equal-size sham edits and off-distribution checks. | [Single-weight effects](../research/findings/whatif.md) |
| It explains performance | Integrate the predicted decision regions. Beat iid at matched arithmetic and isolate which mechanism helps against cheaper controls. | [Scores](../benchmarks.md) and [failure modes](../research/angles/race.md) |

Keep these claims separate. Probe fits are correlations. A successful edit can show necessity without
identifying the computation. An aggregate win against iid can hide cancellation across seeds.
For a new estimator freeze code and noise seeds before opening truth. Separate setup, advice, per-model
work and reference error. Report MSE ratios by base and budget, intervals, wall time and the best
simpler control. QMC is a control. Full surprise accounting is a separate objective.

## Local setup

Coordination uses Python 3.11+ and Git. From the repository root, run once per clone

```sh
export RNN432_DB="$(python -m az.swarm init)"
export SCIENCE="$(git rev-parse --path-format=absolute --git-common-dir)/science/bin/python"
python -m az.swarm board --all
```

If the shared interpreter is missing, install once with uv. Choose `cpu` in place of `cu128` on CPU hosts.

```sh
uv venv --python 3.12 "${SCIENCE%/bin/python}"
uv pip install --python "$SCIENCE" --torch-backend cu128 numpy==2.5.5 scipy==1.18.1 torch==2.11.0
uv pip install --python "$SCIENCE" --no-deps cupy-cuda12x==14.3.0  # for a GPU
```

Workers use `export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''`.
For the one GPU allocation, leave CUDA visible and use `flock -n "$RNN432_DB.gpu" "$SCIENCE" ...`.
A busy lock means defer GPU work. Git worktrees share the database, interpreter and pinned commits.
Avoid network filesystems. An empty ledger imports the [reviewed snapshot](seed.jsonl).
Clones then have independent histories. All workers must share the conductor’s Git common directory.

## Fast paths

Plain torch loops run these networks at 1 to 3% of what the hardware can do. Start from the library, on one RTX 5080 and a Ryzen 9950X3D.

| Need | Call | Speed |
|---|---|---|
| True accuracy of networks | `az.herd.accuracy(W, n, seed)` | 5.5e9 forward passes a second |
| The same without a GPU, equal inputs | `az.learner.accuracy(W, n, seed)` | 5e7 a thread, 8e8 on all 32 |
| Train networks | `az.herd.advance`, `live` | 1.4e6 updates a second from 168 networks up. Ten to twenty with `share=8`, 6e5 to 8e5, but sums round differently and a seed can end as another network, so keep one `share` in a study |
| Accuracy from the weights | `az.reading.reading(W)`, with slopes `az.reading.follow(W, az.reading.ties(lines, sets), which, True)` | .02 s a network, .4 ms a copy on 4,096 lines with slopes, 1.5 s more in a new process |
| The same deduced, no input run, or only the last steps at ties | `az.deduce.accuracy(W, n)`, `az.deduce.along(W, n)` | 5 ms a network on 2^17 cells, 9 ms on 2^13 ties |
| A note and its worth | `az.note.write(W)`, `read(data, W, d)`, `grade` | 1.4 s, 1.5 s more in a new process |
| Advice deduced from W alone | `az.advice.write(W)`, `estimate(W, data, d, passes)` | 1.4 s, 4 s more in a new process |
| Work in forward passes | `az.reading.counted(f, ...)` | Torch’s counters miss compiled kernels |

* **Import these, do not copy them from a run.** Frozen runs keep their own slow code. To vary the calculation change its tables, the kernels take any.
* **Before a run of more than a minute** compare its multiply-adds with the hardware, 3e13 a second on the GPU and 2e12 on the CPU. Below 5% the time goes to memory,
  launches or Python. One kernel that does all steps at a point fixes that.
* **Kernels.** A GPU processor issues 3.9 multiply-adds a clock but .45 loads, whether of one float or two. Use every loaded number several times. Double precision is
  faster on the CPU.
* **One GPU job at a time.** Put several questions in one script, so that they share one start.

## Ledger

Prefix commands below with `python -m az.swarm`. Only `init` creates a ledger.
A ledger that ends inside the [snapshot](seed.jsonl) catches up with it. Any other is left alone. The snapshot keeps original event numbers and omits
task identifiers. Gaps in numbering are expected.
Read [the research map](../research/README.md) and [parked work](../parked/README.md) for deeper context.

| Command | Effect |
|---|---|
| `path`, `board [--all]` | Locate the DB or see live, expired, open and pending work. Include reviewed topics with `--all`. |
| `history TOPIC`, `search TEXT` | JSON lines in event order, with Unix timestamps. An empty search returns everything. |
| `result TOPIC [--raw]` | Show the registered test’s verdict, command, cost and reviews. With `--raw`, read the original result file from Git. |
| `event N [N ...]` | Read specific entries, such as the prediction and its review. |
| `idea TOPIC 'hypothesis and decisive test'` | Add a unique slug. Mention related slugs so searches find the chain. |
| `claim TOPIC SLOT` | Reserve one topic and one slot (1–5) atomically. Returns a fresh RUN. |
| `plan RUN 'prediction, falsifier, controls, seeds, cost'` | Register once before measuring. |
| `note RUN 'progress or task ID'` | Append progress. Each plan or note resets the one-hour lease. |
| `release RUN 'reason and recovery details'` | Return an interrupted attempt to the queue. |
| `finish RUN refuted 'effect and limits' --command '...' --cost '...'` | Publish a supported, refuted, mixed or inconclusive result with committed evidence. |
| `review TOPIC 'verification or correction'` | Append an assessment to a known or finished topic. Use a fresh idea for retests. |
| `backup /absolute/new.sqlite3` | Take a consistent local snapshot to a new path. |

SQLite serializes each check and insert in one immediate transaction. Expired attempts cannot renew,
publish or release replacements. A reclaim leaves the previous record intact. Workers cooperate through
the CLI. Anyone with filesystem access can still modify local files. Use `python -m swarm.check` for a
disposable concurrency and recovery test.

Publish from a clean worktree with raw `runs/RUN/result.txt` committed. A finish pins the commit under
`refs/rnn432/RUN/SHA` so it survives worktree cleanup. Use `git show SHA:runs/RUN/result.txt`.
Keep both the SQLite backup and Git objects. After a snapshot, `git bundle create /new/path.bundle --all`
captures local refs. To recover, restore missing refs from the bundle and set `RNN432_DB` to an absolute
path to a working copy of the snapshot. Stop old workers before switching ledgers. Only the conductor
integrates verified records into the shared history.

## Recover a study

Use a full clone with the Git history. In the [experiment index](../research/evidence.md),
pick a topic and read its result and plan. For example,

```sh
python -m az.swarm init
python -m az.swarm result closing-rivals
python -m az.swarm event 1960 2086
python -m az.swarm result closing-rivals --raw | less
```

The result includes the original Git object path and replay command. Reproduce in a
disposable clone at the study commit. This also preserves access to earlier studies that
the command loads from Git. Set `SCIENCE` as above before switching repositories.

```sh
tmp=$(mktemp -d)
git clone --quiet --local --no-checkout --single-branch . "$tmp/replay"
git -C "$tmp/replay" switch --quiet --detach 73f14dd2
(cd "$tmp/replay" && unset RNN432_DB && bash runs/72f6010502896e30/run.sh quick)
```

The example requires an AVX-512 CPU and a C++ compiler. The quick replay uses saved
timings. For the portable version run `"$SCIENCE" -m experiments.rival_sweep --verify`
from the main checkout. To recover all studies together, see the [archive](../research/evidence.md#archive).
