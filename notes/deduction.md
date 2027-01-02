# Can the accuracy be deduced without running an input?

Yes, as close as you like, but for the same work sampling has a third of the squared error. Running only the last steps turns that around.

| Squared error over sampling's, 12 unseen networks | 4e3 passes | 1.5e4 | 6e4 | 2e5 | 9e5 |
|---|---:|---:|---:|---:|---:|
| `deduce.accuracy`, no runs | 3.1 | 3.2 | 2.8 | 2.6 | 2.7 |

| | 2e3 passes | 9e3 | 4e4 |
|---|---:|---:|---:|
| `deduce.along`, the last steps are run | .61 | .77 | .45 |

## How it works

1. **Cells.** Sort inputs by their arrival order, how many are above zero, which two of the top three are closest and how far apart those are. Such a group is a cone with nine corners. How
   many inputs fall into it is known exactly and is the same for every network.
2. **Lines.** Inside a cell every unit is a linear function. A ReLU that is on or off in the whole cell stays exact. One that switches inside gets the line that fits it best, by a formula.
3. **The answer.** The ten scores are linear too, so how often a wrong one wins in the cell is a small integral.

Smaller cells make the lines better. Their error shrinks with the square of a cell's width.

## Why it loses to sampling

The gap between the two closest leaders decides almost every answer, and a cell fixes that gap. What it averages over, eight other directions, holds only a sixth of the variance and costs 7
passes.

`along` leaves the gap free. All inputs with the same order before the later leader share one line for each unit, with the few bends that matter kept (6 of 160 switches at 8,192 ties). From the
later leader on, 2.9 steps on average, the network is run at the tie and followed along the gap.

## The open problem

**Carry the steps after the later leader for many inputs at once, for less than sampling costs.** Before it, whole families of inputs share their numbers. After it they do not. Within one
arrival order 16 switches differ before the later leader and 8.5 after it, and a single tie only meets 3.5.

## What did not work

* **Means and covariances,** the usual way. On trained networks the result has nothing to do with the truth (correlation -.2). Training adds switches that depend on arrival order and signs
  together, so a method must keep both.
* **Keeping the order of the top two, three or four inputs** and the rest as noise. Correlation .3, .7 and .9, for up to 5e7 passes.
* **After the later leader:** lines at several gaps (1.4 to 3.1 times sampling's squared error). All bends kept (right, but 40 to 100 bends when the leaders come early, which is the network
  rebuilt). Only the 8 bends that matter most (two of ten networks far off).
* **Merging the places of the lower inputs.** Errors come out 8 to 100% too high.
* **Adding what the lines miss as noise.** Turns 2% too low into 7% too high.
* **Other networks as a baseline** to subtract. They explain 31% of the variance, too little to pay.
