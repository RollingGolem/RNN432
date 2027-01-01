# Can a short note replace sampling?

> Yes, up to 4 million samples. A note computed from a network's weights alone gives the accuracy after any small change of them.
> It takes 1.7 kB, the size of the weights, and serves every noise level at once. An answer costs 2.4 forward passes, writing the note a 27th of ARC's full training.
> On 24 new networks the median note is as good as sampling 4,222,350 inputs at noise .0005 and 95,248 at .002 (**R**).
> The calculation behind it holds no number fitted to a true accuracy. It converges and errs by .00008 on clean networks (**R**). Sampling with its work would err by .00006.

**Status:** active

[Output](../../runs/26a004521042bd8b/result.txt) · [Plan](../../runs/26a004521042bd8b/plan.txt) · [Replay](../../runs/26a004521042bd8b/run.sh) · [Calculation](../../az/reading.py) · [Note](../../az/note.py)
Earlier notes: [for one noise level](../../runs/49bd54fe54eb23f4/result.txt) · [for 50 times the work](../../runs/0b1132909459b528/result.txt) · [kept in training](../../runs/8f514a5b0de170d1/result.txt) · [the first](../../runs/d7583415b3a6bbb9/result.txt)

ARC [asks for advice](../prior-work.md) about a network that is deduced from its weights, takes no more room than they do, can be built alongside training and lets
a cheap estimate match sampling. The question here is the test it suggests, noise on the weights. **R** marks predictions registered before networks were scored,
once. On new networks they had not been seen before. ARC's own networks also served to develop the notes.

## How good is a note?

A note is worth as many sampled inputs as would err as much. Medians over networks, the best earlier note, written for noise .002 alone, on the same copies.

| Noise on the weights | 24 new (**R**) | Earlier note | 10 new, a million steps (**R**) | Earlier note | ARC's example | Earlier note |
|---|---:|---:|---:|---:|---:|---:|
| .0005 | 4,222,350 | 32,270 | 487,499 | 1,410 | 1,697,353 | 16,263 |
| .001 | 823,911 | 53,335 | 103,710 | 3,781 | 235,393 | 39,927 |
| .002 | 95,248 | 59,332 | 20,984 | 14,033 | 24,805 | 24,891 |
| .004 | 8,223 | 3,328 | 3,642 | 575 | 2,238 | 460 |

Its rms error on the 24 is .0001, .0003, .0010 and .0040 where copies lose .001, .005, .019 and .066 on average. At .002 the networks reach from 8,759 to 237,843 inputs.
It errs less than the earlier note on each of the 34 new networks at each level. At .002 its squared error is .72 [.62, .77] of that one's on the 24 and .70 [.63, .79] on
the ten. The noise is on the 416 recurrent and output weights, for a note ignores the 16 input weights. With noise on them too it is worth 3,873,682, 764,065, 88,691 and
8,224 inputs in the median of the 24 (exploratory).

* **Edits.** On changes the size of noise .001 that are not noise at all, its squared error is .06 to .34 of the earlier note's in the median of 34 new networks: rank one,
  the inputs or outputs of one unit, the answers only, a twentieth of the weights, rounding, a gain of the whole recurrent matrix (**R**).
* **Fragile networks.** On the three of the ten that lose most at .002, 8 to 13 points, it errs by .0034 to .0044, with .69, .79 and .90 of the earlier squared error.
  ARC's s0 to s4 lose 2 to 11 points, there it is worth 9,952 to 44,430 inputs, the earlier one 5,419 to 33,753 (**R**).

## How is it written?

| Step | Forward passes, median |
|---|---:|
| The [calculation](#what-must-the-calculation-carry) on the network itself gives the level, and for every group of inputs the switches that matter | 3.0e7 |
| Up to 2,048 noisy copies, noise .0004 to .0048, follow these choices by algebra. Each gives its change of accuracy and the slopes in all weights | 7.0e7 |
| 32 folds and 16 curvatures in 16 directions are fitted to them, rounded and coded | 1.5e7 |
| All, every multiply-add counted | 1.1e8 |

* **The sum.** 1 / (accuracy - .1)² = level + slope · y + Σ curvature · y² + Σ height · (√(1 + (fold · y + place)²) - √(1 + place²)) + two terms in the size of the change,
  up to signs and factors. Damage adds up there, and accuracy falls to chance as it grows. The y are what the change has in the 16 directions.
* **Few classes, many orders.** How a change acts depends on the arrival places of the three largest inputs (86 to 94% of its spread over orders, exploratory) and hardly on
  how many inputs are above zero. So a copy sees 504 orders with one class each, 2.5 times sharper than 72 orders with all ten for half the work.
* **Room.** A direction mixes 26 receivers by ten activity patterns. Every number is rounded in steps worth the same and coded by the spread of its direction, pattern and receiver.

## What must the calculation carry?

The network's own bends. Nine inputs arrive in some order, c of them above zero. In such a group most of the 144 switches are settled, 23 on average are not. The scores are
then a formula in the nine sorted values v with nested bends t = W v + G max(t, 0), calculated from the formula one input before.

| Points to a group | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|
| rms error, 24 new (**R** to 128) | .00027 | .00009 | **.00008** | .00010 |
| 10 new, a million steps (**R** to 128) | .00040 | .00015 | **.00009** | .00007 |
| The earlier calculation, points to a cell (exploratory, 72 networks) | .0007 | .0010 | .0011 | |
| Forward passes | 1.0e7 | 1.5e7 | 2.6e7 | 5.2e7 |

| Bends to a group (exploratory, 98 networks) | 8 | 16 | 24 | 32 | 40 |
|---|---:|---:|---:|---:|---:|
| rms error at 128 points | .0024 | .0006 | .00014 | .00009 | .00009 |
| Groups after nine inputs with more undecided | .87 | .69 | .36 | .13 | .04 |

* **Settled switches are exact.** Off ones leave the formula, on ones become their argument. One network has an eigenvalue of 13.7 and multiplies any miss. Start 6700191,
  which [defeated](leaders.md#where-does-it-fail) earlier calculations, reads .8802 where .8801 is true (exploratory).
* **The 32 bends with the most news stay**, what lines and earlier bends leave open about a bend, by what it moves later. Those that go become lines and earlier bends by
  regression.
* **Noise sets the ridge of that regression.** Without it near twins stand in for a bend as large opposing multiples. These cancel in the network and not in a copy, whose
  reading falls by up to .004. With the ridge that noise .002 implies the clean reading gains too, from .0009 to .0004 at 32 points (exploratory).
* **Orders are balanced, not drawn.** 30 cosets of the 504 maps (a x + b) / (c x + d) over the field of eight have any places of the five largest exactly once. Their 15,120 orders
  err by .00009, 5,040 evenly spread ones by .0009 (exploratory).
* **What does not work** (exploratory). Carrying what is left as noise, even of its exact local size, for it is no noise near a tie. Splitting groups along the network's planes.
  Straight hinges and products of values instead of bends. All level off at 2 to 20 times the error of 24 bends.

## What is left in a note?

Error over that of the note as written at noise .002, geometric means of five ordinary networks and of six that lose 9 points or more (exploratory).

| Change | Ordinary | Fragile |
|---|---:|---:|
| The truth in place of the calculation | .96 | .94 |
| Twice the copies, half of them | .96, 1.08 | .95, 1.11 |
| No rounding | 1.00 | .99 |
| Half the room, 16 folds in 12 directions | 1.31 | 1.35 |
| Twice the room, 64 folds in 24 directions | .84 | .81 |

**Room is what limits a note now**, above all on fragile networks, which bend in more places than 32 folds can follow. It is not the calculation: notes fitted to the truth
err by the same 1.35 and .79 with half and twice the room. At this rate half the error takes ten times the room.

## Can it be kept during training?

It need not be. At any age a new one costs .04 of ARC's full training. An earlier note fed with slopes during the second half cost .8 and had 1.23 [1.16, 1.58] times the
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

* **Above its worth sampling wins.** With the work of one reading sampling errs by .00006, with that of one copy by .002. The calculation pays only because one note answers
  any number of questions.
* **Large noise.** At .004 a note errs by .004 to .007 and is worth 8,223 and 3,642 inputs.
* **Fixed points stand for the input values.** The network never runs on them, every step starts from the formulas of the groups. But most groups have at most 32 undecided
  switches, and there the formula is the network on that order. With every bend kept the calculation would be a way of running inputs by order.
* **Chosen with errors in view.** No number is fitted to a true accuracy, but how many bends, points, orders, directions and folds there are was picked on development networks.

## What is open

* Fewer bends. Something shorter than the network's own undecided switches would be an explanation, 32 of them are only a calculation.
* Other sizes of network.
