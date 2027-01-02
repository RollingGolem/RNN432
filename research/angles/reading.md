# Can a network be read for less than sampling costs?

> Yes, for a 13th. Readings of 68 new networks have .078 of the squared error of independent samples that take as much work (**R**).
> Errors are next to ties of two leading inputs. A reading draws ties instead of inputs and follows the network away from each by algebra.
> No number in it is fitted to a true accuracy, and more lines converge.
> It is an integral done well and no shorter explanation. The network runs at every tie, and no bend on a line is spare.

**Status:** active

Two tests, [the first](../../runs/b5df477574934fff/result.txt) ([plan](../../runs/b5df477574934fff/plan.txt), [replay](../../runs/b5df477574934fff/run.sh)) and [the second](../../runs/79f886dd7feb6687/result.txt)
([plan](../../runs/79f886dd7feb6687/plan.txt), [replay](../../runs/79f886dd7feb6687/run.sh)) · [Calculation](../../az/reading.py) · [Kernel](../../az/reading.cu)

**R** marks predictions registered before the networks were grown, and scored once. Both tests read with the same code and are pooled here. Everything else is exploratory.

## Where are the errors?

Next to ties. Half of the errors are gone when noise of .045 shakes the inputs. Call the gap that two leading inputs need before the network tells them apart its blind gap. There are
2.04 leading ties to a unit of gap, so

**error = 2.04 × mean blind gap.**

| Closest leading tie | Ties | Errors | Blind gap |
|---|---:|---:|---:|
| First and second, the third comes before the later of them | .25 | .22 | .048 |
| First and second, the third comes after both | .13 | .08 | .033 |
| Second and third, the first comes before the later of them | .41 | .44 | .054 |
| Second and third, the first comes after both | .21 | .26 | .067 |

Shares are means of 24 networks, gaps medians of the twelve with 131,072 updates, as chance over the density at the tie. After a million the mean gap is .036 and the last kind still the widest. There the network has to
remember which of two inputs was larger and learns only later that it matters. The place of the tie hardly does (.043 to .049 from the third place to the tenth).

## How does a reading work?

1. **Ties.** Every input has a closest leading tie, first with second or second with third, whichever gap is smaller. 2^20 ties come from one Sobol sequence.
2. **Lines.** The later of the two moves down and up as long as their tie stays the closest. Each input lies on one such line. Scores are straight between two flips of a switch,
   so the chance of a wrong answer on a line is a sum of normal integrals. Nothing is left open but the choice of lines.
3. **How often.** Lines come as often as such ties occur, times how much a line tells for its work. Ties near zero and the last kind of the table tell most. That law was learned from
   the spread of lines on other networks. It changes how far a reading spreads and not what it converges to.
4. **Slopes** in all 432 weights come from where the lead of the right answer changes sign. [Notes](note.md) are written from them.

## Does it beat sampling?

| Lines | 2^16 | 2^18 | 2^20 | 2^22 |
|---|---:|---:|---:|---:|
| Forward passes, median | 1.5e5 | 5.9e5 | 2.4e6 | 9.4e6 |
| rms error, 48 new networks (**R**) | .00029 | .00013 | .000060 | .000024 |
| 20 new, a million steps (**R**) | .00021 | .00010 | .000045 | .000017 |
| Squared error over that of as much sampling, all 68 (**R**) | .117 | .095 | .078 | .048 |

Four readings of every network. The first alone, with 2^20 lines and .02 s on a GPU, has .071 [.042, .105] of sampling's squared error on the 48 and .046 [.023, .073] on the 20 (**R**).

* **Copy by copy.** On 128 noisy copies of each of ARC's six networks, one reading each, it is .080, with an rms error of .00004 on the example (**R**).
* **Against the best earlier estimator.** [Refine](integration.md) has .21 for the same work, 2.7 times as much (**R**). On small budgets it stays ahead. Below 1e8 multiply-adds a
  reading has .55 to .20 of sampling's squared error on the [standard suite](../../benchmarks.md), refine .17 to .31.
* **At any age.** From 8,192 to 131,072 updates a reading has .06 to .11 of sampling's squared error.

| Where the gain comes from, 64 networks | Squared error over sampling's |
|---|---:|
| Random lines, as often as such ties occur | .60 |
| As often as they tell | .42 |
| And all 2^20 from one Sobol sequence | .06 |

## Can bends be left out?

No. A line bends 3.65 times on average. Bends go by how little their flip moves any lead until the line ends.

| Bends left on a line | 3.65 | 3.41 | 3.24 | 2.98 | 2.46 | 1.92 | 1.32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| rms error, the 68 (**R**) | .00005 | .00009 | .00023 | .00062 | .0025 | .0060 | .0129 |

Without 7% of them the error is 1.7 times as large, without 11% 4.5 times and no better than sampling. That a tenth less costs at least four times the error was registered. It held in the
first test (5.5) and not in the second (3.5). Followed to eight, four or two bends a side the error is .0012, .0056 and .0206 (**R**).

**There is no compression in this.** One line needs 3.65 bends where 144 switches could flip, but all lines together bend 3.8 million times, and what drops the least of these bends loses
to sampling.

## What does not help

* **Groups of inputs.** Arrival order explains .04 of the variance, order and number above zero .08. Whole planes inside a group still leave .34 to .58.
* **Lines through both ties** of the leader that comes last. They tell more and cost as much more.
* **Work shared between lines** with the same first inputs. What a prefix saves, the likeness of its lines takes back.
* **Other point sets.** Lattices, sorted or crowded designs, pairs with two inputs swapped. Places and coordinates of their own help for the four largest values and not for a fifth.
* **Correcting by what is known.** All lines together must hold all inputs. By how much they miss that does not tell the error.

## Where does it stop?

* **It runs the network** once at every tie, 1.2 of the 2.2 passes of a line. What is deduced is the way from there on. [Deducing what comes before
  the later leader](races.md#what-if-the-gap-is-left-free) as well takes two to five times the squared error for the same work (**R**).
* **Few lines.** The Sobol sequence pays from about 2^13 on.
* **One size.** Ten inputs and 16 units. The law of ties and the kernel are written for them.
