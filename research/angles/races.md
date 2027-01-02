# How much can be deduced without running an input?

> The accuracy to .0001 and what any small change of the weights does to it, at 3 to 4 times the squared error of as much sampling (**R**).
> That calculation fixes the gap between the two leaders, the one variable that decides. With the gap free it has a sixth of the error and beats sampling at five sizes (**R**).
> Then the last three of ten steps are followed at single ties. No way was found to carry them for many inputs at once that beats sampling.
> Advice deduced in 1.7 kB has 1.5 to 1.8 times the squared error of a [note](note.md) fitted to 4,096 changed copies, and no copy is ever calculated (**R**).

**Status:** active

Two tests, [no input](../../runs/352f6f7f9e0daaa6/result.txt) ([plan](../../runs/352f6f7f9e0daaa6/plan.txt), [replay](../../runs/352f6f7f9e0daaa6/run.sh)) and
[the free gap](../../runs/f3b8130134ddfbb8/result.txt) ([plan](../../runs/f3b8130134ddfbb8/plan.txt), [replay](../../runs/f3b8130134ddfbb8/run.sh)) · [Calculation](../../az/deduce.py) · [Kernel](../../az/deduce.cu) · [Advice](../../az/advice.py)

**R** marks predictions registered before the networks were grown, and scored once. All 19 held. Everything else is exploratory,
on 108 networks of earlier studies ([numbers behind the free gap](../../runs/f3b8130134ddfbb8/explored.txt)).

## How is a network read without inputs?

1. **Cells.** An input belongs to an arrival order, a number of values above zero and a closest leading tie, first with second or second with third. Fix the gap of that tie as a share of
   the other gaps. What is left is a cone with nine edges, and each input in it is a sum of nine vertices with independent exponential weights.
2. **Their law.** A network without constants only minds the direction of its input, and a Gaussian gives the direction of x the weight |x|^-10. So shares of cells are exact and the same for
   every network.
3. **Lines.** Over a cell a unit is a line through the vertices. Where all nine agree on its switch it stays one. Any other gets the line closest to its ReLU, and that is a formula. The positive
   and the negative parts of its argument are exponentials that race each other, and which of two ends first is a coin.
4. **The answer.** The ten scores are lines too, so a wrong one is an integral over nine exponentials.

| Cells (**R**) | 512 | 2,048 | 8,192 | 32,768 | 131,072 | 524,288 |
|---|---:|---:|---:|---:|---:|---:|
| Forward passes | 3.8e3 | 1.5e4 | 5.7e4 | 2.2e5 | 8.8e5 | 3.5e6 |
| rms error, 24 new networks | .0096 | .0052 | .0026 | .0013 | .00056 | .00031 |
| Squared error over that of as much sampling, 34 new | 3.45 | 3.70 | 3.62 | 3.32 | 2.88 | 3.01 |

Four million cells err by .00013 for 2.8e7 passes. The best earlier calculation without inputs erred by .00063 for 1.1e8, 24 times the squared error (**R**).

What lines miss goes with the square of a cell's edge. Uncut orders miss 4.0% of the errors, after 6, 12, 18 and 24 halvings 1.8, .7, .2 and .03%.

## Why does that not beat sampling?

It averages over the wrong variables. Each cell averages eight dimensions in closed form, for ten times the work of one input, and they hold a sixth of the variance (**R**). What is
left is whether this gap was wide enough in this order. So integrate over the gap. Squared error over that of as many plain inputs, with every member of a family answered exactly:

| What one family covers | 512 families | 2,048 | 8,192 |
|---|---:|---:|---:|
| A cell at one gap, as above | .47 | .51 | .52 |
| One tie, all its gaps | .11 | .10 | .09 |
| Eight ties of one arrival order, 2 gaps | .25 | .19 | |
| The same, 4 gaps | .12 | .17 | |
| The same, 8 gaps | .08 | .08 | |
| The same, all gaps | .07 | .05 | .03 |

## What if the gap is left free?

1. **Ties** come from the law of a [reading](reading.md), and each stands for all its gaps. They only move the later leader, so nothing before it changes.
2. **Families.** All inputs whose values before the later leader have one order and the same signs. A unit is a line in these values, one number for each, at step t only t numbers.
   It is worked out from the weights once for the whole family, and no weight meets a value of the tie.
3. **Few bends.** An undecided switch becomes its closest line. Only where its bend tells later units enough it stays, as a number of its own.
4. **The gap.** From the later leader on the boundary is followed along the gap by algebra, from flip to flip. These are 2.9 of 10 steps on average, and they are run at the tie.

| Ties (**R**) | 512 | 2,048 | 8,192 | 32,768 | 131,072 |
|---|---:|---:|---:|---:|---:|
| Forward passes | 2.0e3 | 8.9e3 | 4.1e4 | 1.9e5 | 8.6e5 |
| rms error, 48 new networks | .0062 | .0029 | .0012 | .00059 | .00025 |
| Squared error over that of as much sampling, 60 new | .70 | .69 | .57 | .59 | .54 |
| Over that of cells at one gap | .17 | .18 | .16 | .17 | .15 |
| Bends kept in a family | 1.2 | 3.4 | 6.4 | 10 | 14 |
| For comparison, over sampling, the network run at the ties from the start | .35 | .31 | .22 | .17 | .11 |

* **Few neurons matter.** With 6.4 of 160 switches bent the rate of errors on the same ties is within .44% of the one with the network run there, rms over networks. With none it is off by
  5.3% (**R**).
* **What it costs to deduce.** Running the network at the ties has a half to a fifth of the squared error for the same work (**R**). A form over a family takes t numbers for each unit
  where a run takes one.
* **Zeros.** Kernels skip products by zero, and sampling is counted in full passes. If it skipped them too the third line would read .97, .96, .80, .83 and .75, and that of the cells
  4.8 for 3.45.

## Why are the last steps not deduced?

Along its gap a tie meets 3.5 flips. But inside a whole order 16 switches differ before the later leader and 8.5 after it. Three ways were tried.

* **Lines at several gaps,** straight between them, every step deduced. At 512 to 32,768 cells 1.4 to 3.1 times sampling's squared error, for 12 to 16 passes a cell.
* **All bends after the later leader kept.** If it is among the last three inputs to come, whole orders are right within 2%, for half of sampling's squared error at best. If it is
  among the first five it takes 40 to 100 bends, which is the network rebuilt, and one network is still off by a third.
* **Bends by rank.** With the 8 that tell most, before and after, two of ten networks come out 1.7 and 3.8 times too bad. Far from the tie the lines of the others run away.

**This is what stands between deduction and sampling.** A line over nine dimensions takes nine numbers for each unit, as many as nine ties. Averaging over them is worth two to four ties. It pays
where orders share their numbers, before the later leader, and not after it.

## What can be deduced about a change?

An answer is lost when its lead over some rival goes. At a point of each of 524,288 cells the lines give, for W alone, the leads over three rivals, their slopes in all 432 weights and how they
bend. Then the loss after any change d is a formula, the share of points where lead + slope · d + bend falls below zero. Advice is this formula, projected on the form of a
[note](note.md) at 4,096 changes and coded in 1,700 to 1,726 bytes. Writing it takes 9.5e7 passes, an answer 2.4.

| Noise on all 432 weights (**R**) | .0005 | .001 | .002 | .004 |
|---|---:|---:|---:|---:|
| Squared error over that of the fitted note, 34 new networks | 1.76 | 1.56 | 1.51 | 1.66 |
| The same, ARC's six | 1.29 | 1.59 | 2.02 | 2.22 |
| Worth in sampled inputs, median of 24 new | 2,415,531 | 648,241 | 86,845 | 6,883 |
| The fitted note's | 6,344,362 | 1,109,168 | 116,648 | 10,600 |
| Correlation with the truth | .998 | .997 | .994 | .986 |
| Worth, median of ten new, a million steps | 1,477,006 | 385,322 | 42,920 | 3,250 |

* **Edits of the size of noise .001** (**R**), squared error over the note's: rank one 1.46, one unit's inputs 1.64, one unit's outputs 1.34, answers only 1.58, a twentieth of the weights 1.47,
  rounding 1.71. For a gain of the recurrent matrix or a change of the input weights it is 4 to 5, with an rms error below .0002.
* **With more work it gets better** (**R**). Cells of W + d and of W join the advice, weighed by what each is known to miss. With 7.6e3, 5.8e4 and 8.8e5 passes a change of .002 has
  .13, .86 and 4.3 times the squared error of as much sampling.
* **It is no sampling in disguise.** From uncut orders advice has 2.4 times the note's squared error at .001, from cells halved 30 times 1.5.

## What did not help

* **Places of the lower values merged into one family.** With those of the leading three, four and five kept the rate comes out 100, 33 and 8% too high.
* **What lines miss, added as independent noise.** It turns a rate 2% too low into one 7% too high.
* **Other networks as a control.** The errors of 96 others in the same cells explain 31% of the variance.
* **Tables.** The exact scores at the vertices of a cell explain 11%, those of every set of places taken alone 1%.
* **Weights that make few orders stand for all** in every pair of places. The Sobol sequence does that already.

## Where does it stop?

* **More work, smaller families.** At 524,288 cells an edge is a thirtieth of an order's and 1.6 of 144 switches are open in a cell. With 131,072 ties 14 bends are kept. Both end
  in the network itself.
* **Chosen with errors in view.** How often cells are drawn and halved, which bends stay and how many changes the advice is projected at was picked on development networks.
