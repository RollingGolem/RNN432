# RNN432, the workshop

ARC trained a 432-weight network to read ten numbers and point to the second largest, and [asks](https://www.alignment.org/blog/ambitious-mechanistic-estimation/) whether its
accuracy can be deduced from the weights as well as sampling measures it. Here we try ideas on that. What works moves to [RNN432-Presentation](https://github.com/RollingGolem/RNN432-Presentation).

**The network:** 16 ReLU units without constants. Start at h = 0, for each input h = ReLU(R h + a x), then answer with the largest of O h. Inputs are independent standard normals.

## The questions

| | Question | Best so far | What is missing |
|---|---|---|---|
| 1 | Can we get the accuracy without running inputs, as well as sampling with the same compute? | Yes. On 600 new networks, [propagating order cones](notes/deduction.md) gives .518 times sampling's MSE at 1,776 passes and .615 at 26,630. Both wins survive giving sampling 1.4× as many draws | Sampling catches up near 52,000 passes and wins by 104,000 |
| 2 | Almost all errors are near-ties of two of the top three inputs. Is there a shorter account of what happens there than running the network? | No. [Following the network from ties](notes/reading.md) has .07 of sampling's squared error, but it runs the network at every tie and no step can be left out | Any compression |
| 3 | Can advice no larger than the weights predict what a small change of them does, without being fitted to changed copies? | Yes. [Deduced advice](notes/advice.md) beats sampling on weight noise and single-weight edits. At noise .002 it is worth 83,000 samples on the short training schedule, rising to 10.5 million with more work | The first refinement can hurt. Updating advice during training is expensive |
| 4 | Can we estimate failures too rare for sampling to see? | [Deduction](notes/rare.md) has 2 to 4 times sampling's squared error, for rare failures as for common ones | An edge that grows as failures get rarer |
| 5 | Can the structure that makes this work be found from the weights or the training, without telling the method that the task is second-argmax? | Nothing. Every method here is built around the order of the inputs | Everything |

## The rules

* **No runs.** An answer to 1, 3 or 4 comes from the weights. If a method runs the network anywhere, say so next to its score.
* **Same work.** Compare with sampling at equal multiply-adds, everything counted that depends on the network. 2,880 make one forward pass.
* **Nothing fitted** to true accuracies or to changed copies of the network.
* **Advice fits in the weights,** 1,728 bytes, and costs less to write than training did, 3e9 passes.

## Trying an idea

1. Write a function in `ideas/NAME.py`. `uv run score.py -h` says what it gets and returns.
2. `uv run score.py accuracy ideas.NAME.f` compares it with sampling on ARC's six networks, in seconds. Without a name it scores the best so far. Add `--step 2` to see every doubling.
3. **It loses?** Add a line to *What did not work* in the note of its question and delete the file. Do not score it on more networks.
4. **It wins?** Add `--fresh`. That grows 12 networks nobody has seen and scores it there, in about a minute. If it still wins, move it into `az/`, remove what it beats and update the table above.

That is the whole process. No registrations, plans, run folders or reports.

## What is here

| | |
|---|---|
| `score.py` | Scores ideas on questions 1, 3 and 4 |
| `az/cones.py` | Accuracy by propagating distributions on whole orders |
| `az/sheet.py` | Sobol bands used to refine advice |
| `az/deduce.py` | Cells for rare failures and the derivatives used to write advice |
| `az/reading.py` | The accuracy by following the network from ties |
| `az/advice.py`, `az/note.py` | Advice deduced from the weights, and a note fitted to noisy copies to compare it with |
| `az/nets.py`, `az/herd.py` | ARC's six networks and their true error rates, growing new ones, counting errors |
| `notes/` | One page for each question: how it works, what limits it, what did not work |
| `web/` | The [public site](https://rollinggolem.github.io/RNN432/) about the circuit inside ARC's example |

Needs [uv](https://docs.astral.sh/uv/), g++ and an NVIDIA GPU. Everything older, such as how the networks learn and which units do what, is at the tag `archive-2027-01-01`.

The networks are [ARC's](https://github.com/alignment-research-center/alg-zoo).
