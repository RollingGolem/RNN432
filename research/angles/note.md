# Can a short note replace sampling?

> Yes, up to 6 million samples. A note computed from a network's weights alone gives the accuracy after any small change of them.
> It takes 1.7 kB, the size of the weights, covers all 432 and serves every noise level at once. An answer costs 2.4 forward passes, writing the note a 31st of ARC's full training.
> On 24 new networks the median note is as good as sampling 6,350,128 inputs at noise .0005 and 108,144 at .002 (**R**).
> It is written from [readings](reading.md) of noisy copies, which hold no number fitted to a true accuracy.

**Status:** active

[Output](../../runs/79f886dd7feb6687/result.txt) · [Plan](../../runs/79f886dd7feb6687/plan.txt) · [Replay](../../runs/79f886dd7feb6687/run.sh) · [Note](../../az/note.py) · [Fit and coder](../../az/note.cpp)
Earlier notes: [before the last repair](../../runs/b5df477574934fff/result.txt) · [without the input weights](../../runs/26a004521042bd8b/result.txt) · [for one noise level](../../runs/49bd54fe54eb23f4/result.txt) · [for 50 times the work](../../runs/0b1132909459b528/result.txt) · [kept in training](../../runs/8f514a5b0de170d1/result.txt) · [the first](../../runs/d7583415b3a6bbb9/result.txt)

ARC [asks for advice](../prior-work.md) about a network that is deduced from its weights, takes no more room than they do, can be built alongside training and lets
a cheap estimate match sampling. The question here is the test it suggests, noise on the weights. **R** marks predictions registered before networks were scored,
once. On new networks they had not been seen before. ARC's own networks also served to develop the notes.

## How good is a note?

A note is worth as many sampled inputs as would err as much. Noise on all 432 weights, medians over networks, and the best earlier note on the same copies.

| Noise on the weights | 24 new (**R**) | Earlier note | 10 new, a million steps (**R**) | Earlier note | ARC's example | Earlier note |
|---|---:|---:|---:|---:|---:|---:|
| .0005 | 6,350,128 | 4,357,245 | 1,222,588 | 1,082,719 | 2,540,851 | 1,772,060 |
| .001 | 1,009,181 | 859,424 | 201,367 | 157,396 | 355,430 | 211,631 |
| .002 | 108,144 | 104,780 | 24,779 | 23,787 | 30,310 | 22,400 |
| .004 | 9,928 | 8,745 | 3,490 | 3,381 | 2,626 | 2,536 |

Its rms error on the 24 is .0001, .0003, .0010 and .0036 where copies lose .001, .005, .017 and .058 on average. Its squared error is .90, .86, .90 and .93 of the earlier note's in
the median of the 34, and .87, .90, .93 and .95 when the noise spares the input weights (**R**). For no change at all it errs by .00007, no more than a reading.

* **Edits.** On changes the size of noise .001 that are not noise at all its squared error is below the earlier note's in the median of the 34 (**R**): answers only .08, one unit's inputs
  .66, a gain of the recurrent matrix .01, rounding .96, a twentieth of the weights .84, rank one .78, one unit's outputs .97.
* **The 16 input weights.** Noise on them alone moves accuracy by .0004. A note follows with r .99 in the median and .93 at the lowest, is worth 19 million inputs and has .10 of the squared
  error of one that ignores them (**R**). Their gain changes nothing at all, for a network without constants only gets its inputs in another unit.
* **Fragile networks.** On the three of the ten that lose most at .002 its squared error is .99, .82 and .97 of the earlier note's, on ARC's s0 to s4 .86 to 1.07, where it is worth
  10,376 to 52,702 inputs (**R**). At .004 the median of these eight is 1.01. A prediction below 1 failed there.

## How is it written?

| Step | Forward passes, median |
|---|---:|
| [Readings](reading.md) of the network itself give the level and the slopes of its input weights | 5.8e6 |
| 4,096 noisy copies, noise .00033 to .0048 on all weights, each read on 4,096 lines, give changes of accuracy and slopes in all weights | 7.8e7 |
| 32 folds and 16 curvatures in 16 directions are fitted to them, rounded and coded | 1.4e7 |
| All, every multiply-add counted | 9.8e7 |

* **The sum.** 1 / (accuracy - .1)² = level + slope · y + Σ curvature · y² + Σ height · (√(1 + (fold · y + place)²) - √(1 + place²)) + terms in the size of the change, in the gain of the
  recurrent weights and in the input weights, up to signs and factors. Damage adds up there, and accuracy falls to chance as it grows. The y are what the change has in the 16 directions.
* **Two things are read at the network itself.** Directions are made for noise on all weights. They miss how the 16 input weights act there, on fragile networks answers even ran against
  the truth (r down to -.70, exploratory), and how the network takes a gain of its recurrent matrix, which goes ten times as far along itself as noise .002 does. Now 16 slopes and two readings
  with these weights grown and shrunk go into the note. For this gain its squared error is .01 of the earlier note's, lower on 34 of 34 (**R**). Before the repair it was 1.00, the
  one failure among thirteen predictions of the first test.
* **Slopes are what costs.** With slopes from a quarter of the lines the squared error grows by a fifth. Values from twice the lines do not help (exploratory).
* **Room.** A direction mixes 26 receivers by ten patterns of 17 senders, the units and the input. Every number is rounded in steps worth the same and coded by the spread of its direction, pattern
  and receiver.

## What is left in a note?

Error over that of the note as written at noise .002, geometric means of 25 networks and of the nine that lose three points or more there (exploratory, the 34 of the first test).

| Change | 25 networks | Nine fragile ones |
|---|---:|---:|
| Four times the lines to a copy | .96 | .97 |
| Twice the copies, half of them | .98, 1.04 | .98, 1.06 |
| The same numbers in 2,600 bytes | .93 | .94 |
| Half the room, 24 folds in 12 directions | 1.47 | 1.40 |
| Twice the room, 48 folds in 24 directions | .83 | .84 |

**Room is what limits a note.** More copies and sharper readings help little. At this rate half the error takes more than ten times the room.

## Can it be kept during training?

It need not be. At any age a new one costs .03 of ARC's full training. An earlier note fed with slopes during the second half cost .8 and had 1.23 [1.16, 1.58] times the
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

* **Large noise.** At .004 a note errs by .0036 on the 24 and is worth 9,928 and 3,490 inputs.
* **The calculation runs the network.** A note is deduced from [readings](reading.md), and these follow the network from a million ties. [Advice
  deduced without a run](races.md#what-can-be-deduced-about-a-change) has 1.5 to 1.8 times its squared error (**R**).
* **Chosen with errors in view.** No number is fitted to a true accuracy, but how many copies, lines, directions and folds there are was picked on development networks.

## What is open

* A shorter account than folds in directions.
* Other sizes of network.
