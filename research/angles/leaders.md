# What must a calculation carry to see luck?

> The arrival order of the leading values and their signs. With four, the weights alone rank finished networks at r .73 to .88.
> The .88 is the registered test on 96 networks, the .73 all 192, one of which defeats it. Ordinary deduction gets −.23 and −.18.
> No input is run and nothing is fitted. An estimate costs about 5e7 forward passes, so sampling is far better at equal work.
> [Cells of arrival orders](races.md) err by .00013 for half the work, without a run. [Reading next to ties](reading.md) errs by .00006 for a twentieth and beats sampling.

**Status:** active

[Raw output](../../runs/7e5263014253c0c0/result.txt) · [Plan](../../runs/7e5263014253c0c0/plan.txt) · [Calculation](../../runs/7e5263014253c0c0/leaders.py) · [Best case](../../runs/7e5263014253c0c0/ladder.py) · [Replay](../../runs/7e5263014253c0c0/run.sh)

**R** marks eight predictions registered before 192 fresh networks were grown on ARC's recipe, and scored once. All held.

## Where does ordinary deduction go blind?

[Covariance propagation](../../parked/research/angles/adf.md) carries means and covariances of the units from input to input. Correlation between the calculated and
the true accuracy across the 192 networks:

| Updates | True accuracy | Ordinary | Two leaders | Three leaders |
|---:|---:|---:|---:|---:|
| 8,192 | .603 | .72 [.66, .78] | .90 | .96 |
| 16,384 | .746 | .06 [−.06, .17] | .66 | .81 |
| 32,768 | .823 | −.00 [−.13, .14] | .56 | .76 |
| 65,536 | .859 | −.12 [−.24, .00] | .46 | .69 |
| 131,072 | .889 | −.18 [−.29, −.06] | .30 | .56 |

It loses networks in the window where [their luck](../findings/fate.md) starts to show in accuracy.

## What is missing?

Take every step exactly, but redraw each state from what a summary keeps. What is left is the best such a calculation could do. Development networks:

| The summary keeps | Accuracy, true .884 | r with true |
|---|---:|---:|
| Means and covariances of units and leaders | .450 | −.23 |
| Leaders in true order, units a line through them plus noise | .458 | −.22 |
| Means and covariances, by how many leaders are above zero | .609 | −.25 |
| Order and signs, two leaders | .724 | .51 |
| Order and signs, three | .810 | .74 |
| Order and signs, four | .846 | .89 |
| Change from three when all sixteen on/off states are added (**R**) | +.005 | −.01 |
| Change from three when the values of two more are added without places (**R**) | +.008 | −.01 |

* **Order and signs work together.** Either alone stays blind (**R**, −.17 and −.13).
* **Why it works.** Gaps between ordered values are never negative and the networks have no constants, so zero acts as one more leader. Within one order and sign
  pattern most gates are settled, and the units are close to a line through the leading values.
* **Places, not values.** Knowing what lower inputs are worth adds nothing until their places are known too.

## The calculation

A group is the places of the K largest inputs so far and how many are above zero. Places are uniform. The leading values have a known law, the same for every
network. Each group carries the units as a line through those values plus Gaussian noise. A new input becomes a leader or stays below them. Normal integrals
give means and covariances after the ReLU, and Gauss rules in the exponential spacings of ordered values average them. Finer rules move an estimate by up to
.005 with four leaders and .015 with three.

| 96 finished networks, true .885 (**R**) | Calculated | r with true | rms error |
|---|---:|---:|---:|
| Ordinary deduction | .380 | −.23 [−.39, −.06] | .517 |
| Two leaders | .761 | .34 [.11, .52] | .142 |
| Three leaders | .835 | .73 [.63, .81] | .066 |
| Four leaders | .878 | .88 [.83, .92] | .025 |

* **It notices a rescue** (**R**). [Heat](../findings/fate.md#can-a-settled-end-be-undone) lifts the weakest third by .059 [.047, .071]. Four leaders report +.079 [.062, .097],
  ordinary deduction −.037 [−.075, −.001].
* **It follows weight noise** (**R**). On copies of ARC's example with noise of sd .004 it ranks accuracy at r .96 [.82, .99]. The level reads .060 low and the error
  spreads by .014 around that.
* **Another recipe.** On 32 networks grown hot in 16,384 updates r is .81 [.60, .93] (exploratory).

## What does training add in that window?

Split the variance of the on/off states into a part decided by the places and signs of four leaders and the rest (**R**). Units count by their share of the scores.

| Updates | 8,192 | 16,384 | 32,768 | 65,536 | 131,072 |
|---|---:|---:|---:|---:|---:|
| Decided by arrival order | .142 | .211 | .253 | .278 | .293 |
| Undecided | .069 | .070 | .066 | .063 | .058 |

Training adds switches thrown by arrival order and nothing else. The decided part ranks accuracy at r .5 to .6 at every age, the undecided part at −.1 to .1.

## Where does it fail?

* **An unstable network.** On the other 96 networks r is .64 [.47, .88], on all 192 .73 [.58, .88]. Start 6700191 is right on .88 of inputs and is given .50. Its recurrent
  matrix has an eigenvalue of 2.03, the others at most 1.52. Real switches keep that growth in check, a small error of the summary doubles at every step.
  A [reading next to ties](reading.md) gives .880, as is true.
* **It knows when it fails.** The jump from three to four leaders ranks the error at −.86. It is .28 for that network and .045 at the median (exploratory).
* **It exaggerates.** Networks with many units always on are read too low. Its spread between networks is .048 against .036.
* **Cost.** Two, three and four leaders take 7e4, 2e6 and 5e7 forward passes. Sampling with as many inputs errs by 5e-5.
* **No short list of groups would do.** Half of the errors need 24% of the 720 three-place orders, and a network's own pattern at 32,768 updates has r .38 with the one
  at its end. A registered test on the 192 networks [refuted](../../runs/1e0c47d7ef2487b6/result.txt) that idea. What works as advice is [a note on the weights](note.md).
