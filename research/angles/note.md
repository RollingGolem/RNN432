# Can a short note replace sampling?

> Yes, up to tens of thousands of samples. A note computed from a network's weights alone gives the accuracy of its noisy copies.
> It takes 1.7 kB, the size of the weights. An answer costs 2.3 forward passes, writing the note a tenth of ARC's full training. On 16 new networks the median note
> errs by .0017, as good as sampling 38,914 inputs, and the worst is as good as 15,248 (**R**). On ARC's example it errs by .0019.
> The calculation behind it holds no number fitted to a true accuracy and errs by .0008 on clean networks (**R**). It has not converged, and how finely it divides
> the inputs was chosen with errors in view. Run on its own it is far dearer than sampling.

**Status:** active

[Output](../../runs/49bd54fe54eb23f4/result.txt) · [Plan](../../runs/49bd54fe54eb23f4/plan.txt) · Calculation, [all groups](../../runs/49bd54fe54eb23f4/places.py) and [fine](../../runs/49bd54fe54eb23f4/orders.py) · [Note](../../runs/49bd54fe54eb23f4/advice.py) · [Replay](../../runs/49bd54fe54eb23f4/run.sh)
The same numbers 50 times faster: [calculation](../../az/reading.py) · [note](../../az/note.py)
Earlier notes: [for 21 times the work](../../runs/0b1132909459b528/result.txt) · [kept in training](../../runs/8f514a5b0de170d1/result.txt) · [the first](../../runs/d7583415b3a6bbb9/result.txt)

ARC [asks for advice](../prior-work.md) about a network that is deduced from its weights, takes no more room than they do, can be built alongside training and lets
a cheap estimate match sampling. The question here is the test it suggests, noise on every weight. **R** marks predictions registered before networks were scored,
once. On new networks they had not been seen before. ARC's own networks also served to develop the notes.

## How good is a note?

A note is worth as many sampled inputs as would err as much. Noise of sd .002 on every weight. Medians with the lowest and highest network, the earlier note on the same copies.

| Networks (**R**) | Copies lose | r with the truth | rms error | Worth, inputs | Earlier note |
|---|---:|---:|---:|---:|---:|
| 16 new | .020 | .994 [.970, .997] | .0017 [.0007, .0033] | 38,914 [15,248, 277,420] | 29,905 on 8 of them |
| 10 new, trained a million steps | .059 | .992 [.961, .998] | .0031 [.0018, .0076] | 10,715 [3,694, 30,808] | 8,368 |
| ARC's example | .033 | .997 | .0019 | 20,788 | 20,806 |
| ARC's five others | .086 | .992 [.981, .994] | .0038 [.0014, .0055] | 10,720 [5,670, 41,014] | 6,409 |

Its squared error is .70 [.55, .76] of the earlier note's on 8 new networks and .87 [.69, 1.13] on the ten, lower on 7 of the 8 and on 7 of the ten (**R**).

## How is it written?

| Step | Forward passes |
|---|---:|
| Slopes of the calculation at 200 noisy copies, 192 with two known places and 8 with three, show the 24 directions along which noise matters | 5.0e7 |
| Runs with three places at 55 points along them make every curve of a group a polynomial in the noise | 5.3e7 |
| These give the accuracy and its slopes at 1,024 copies. The last input is exact, on points drawn where answers turn | 4.0e7 |
| 24 folds and a curvature for every direction are fitted to them, rounded and coded | 1.2e7 |
| The [fine calculation](#what-must-the-calculation-carry) at a few other copies gives tilt and level | 1.3e8 |
| All, every multiply-add counted | 2.9e8 |

* **Folds.** Accuracy = level + slope · y − Σ curvature · y² / 2 − Σ height · √(1 + (fold · y + place)²). A boundary of the network that shifts costs in proportion to the shift.
* **Room.** A direction mixes 26 receivers, 16 units and 10 answers, by ten activity patterns. Every number is rounded in steps worth the same accuracy and coded by the
  spread of its direction, pattern and receiver.
* **Own points.** Every copy behind the level has points and arrival orders of its own. A shared set puts up to .001 into the level, however many copies there are.

## What must the calculation carry?

Inputs are grouped by the arrival places of the four largest, how many of these are above zero and how close they lie. In a group the units are curves in the input
values, calculated from the curves one step before. What the curves miss is the leftover. With [order and signs](leaders.md) alone the calculation errs by .044.

| Reading of clean networks, rms error | 24 new (**R**) | 10 new, a million steps (**R**) | ARC's six | Forward passes |
|---|---:|---:|---:|---:|
| Nothing fitted | **.0008** | **.0006** | .0007 | 1.1e8 |
| Two shares fitted to the true accuracy of 86 other networks | .0028 | .0034 | .0012 | 9e7 |

* **Dropped, the leftover reads high.** Near a tie errors grow with the size of the tie's offset, whatever its sign. A curve that misses part of the offset shrinks it.
* **Carried as noise, it reads low.** Noise blurs the gaps to all nine rivals where the nearest decides, and the leftover's calculated size is 1.07 to 1.89 times the true
  one, because new bends undo part of an old leftover. Even handed on unchanged, from one input to another of its small cell, it reads .003 to .027 low, which
  suggests that it is smaller near a tie than elsewhere (exploratory).
* **So it is made small.** On 5,040 of the 362,880 arrival orders of nine inputs a fine calculation runs besides, straight lines in 64 cells of how close neighbouring
  values are. Only the difference of the two counts, at the same points. On 720 orders come steps for the depth of the lowest value and for the third pair.
* **It has not converged.** The lines of a cell go through 32 points. With 64 the reading is .0005 higher and errs by .0012 and .0009 in place of .0008 and .0006
  (exploratory). Few points scatter the lines, which reads low and hides part of what dropping adds. No number is fitted, but this one was picked with errors in view.
* **It follows single copies.** On 64 noisy copies of ARC's example it errs by .0002, the fitted rule by .0007 (**R**).

## What is left in a note?

What every step adds to the error of a note, in 1e-4, its level aside. Medians of seven ordinary networks and of six where the noise costs 7 to 21 points (exploratory).

| In place of the truth | Ordinary | Fragile |
|---|---:|---:|
| Three known places and the tilt | 8 | 15 |
| 24 directions | 8 | 19 |
| Curves that are polynomials in the noise | 6 | 27 |
| 24 folds | 6 | 33 |
| 1,728 bytes | 10 | 34 |
| All | 19 | 53 |

In ordinary networks nothing stands out. Fragile ones bend more often than 24 folds can. Four times the samples gain 2 to 11%.

## Can it be kept during training?

It need not be. At any age a new one costs .09 of ARC's full training. An earlier note fed with slopes during the second half cost .8 and had 1.23 [1.16, 1.58] times the
squared error of one written afterwards (**R**), left alone since half time 5.0 [2.1, 10.3] times.

**Training moves the network, not what is fragile in it.** In the second half the weights move 20 times as far as the noise. Twelve directions found at half time still hold
97 to 99% of how the slope varies at the end (exploratory, three networks).

## What does a note say?

Get right how hard the network's usual activity drives each unit. The strongest directions each push a fixed mix of units by that one pattern.

* In ARC's example 90% of the calculated damage goes through five units, the [comparators and the running maximum](../findings/circuit.md). The calculation was not
  told. [Noise put on single rows](../findings/noise.md) shows the same.
* On the real networks the sixteenth of the noise that changes these drives does .68 [.48, .86] of the damage, a random sixteenth .03. In ARC's example the five
  drives, of 256 numbers, do .60 (exploratory).

## Where does it stop?

* **Above its worth sampling wins.** With the work of one reading sampling errs by .00003. The calculation pays only because one note answers any number of questions.
* **The level.** A note inherits the error of the fine calculation as a wrong level, .0012 rms on the new networks. That costs the sharpest notes most.
* **Fragile networks.** Where the noise costs 8 points or more, notes err by .004 to .008. On the three most fragile of the ten trained a million steps the squared error is
  1.13 to 1.49 times the earlier note's (**R**).
* **One noise level.** A note serves the noise it was written for.
* **Fixed points stand for the input values.** The network never runs on them, every step starts from the curves of the groups. With ever more orders and ever smaller
  cells the fine calculation would turn into running inputs.

## What is open

* A calculation that converges. The truth lies 8 to 44% of the way from the leftover dropped to the leftover handed on, and the share differs by network (exploratory).
* A note for every noise level, and other sizes of network.
