# What happens next to a tie, and is there a shorter account of it?

Errors are almost all next to ties. Following the network away from ties gives its accuracy with .07 of sampling's squared error for the same work, the best number we have. But it runs the
network at every tie, and we found nothing that can be left out.

| `reading.reading`, 12 unseen networks | 1e3 passes | 2e4 | 3e5 | 1e6 |
|---|---:|---:|---:|---:|
| rms error | .0056 | .0009 | .00018 | .00008 |
| Squared error over sampling's | .32 | .14 | .09 | .07 |

## How it works

1. **Ties.** Every input has a closest tie, the largest input with the second or the second with the third. Draw ties instead of inputs, evenly spread.
2. **Lines.** Move the later of the two inputs up and down. Between two switches of a unit everything is linear, so where the answer turns wrong is found by algebra.

Most of the gain is from spreading the ties evenly. Random ties have .42 of sampling's squared error, evenly spread ones .06.

## What the errors look like

Call the gap two leading inputs need before the network tells them apart its blind gap. Then **error rate = 2.04 x mean blind gap**, which is about .045 after 131,072 updates and .036 after a
million. It is widest for a tie of second and third when the largest comes after both. The network has to remember which was larger and learns only later that it matters.

## Why we think it does not compress

* **Every bend counts.** A line bends 3.65 times on average, of 144 switches that could. Without the least important 7% of bends the error is 1.7 times as large, without 11% it is 4.5 times and
  sampling wins.
* **Groups do not help.** Arrival order explains 4% of how blind gaps vary, order and signs 8%. A linear fit inside each group still leaves 34 to 58%.

## What did not work

* Lines through two ties at once. They tell more and cost as much more.
* Sharing work between lines with the same first inputs. Such lines are too alike.
* Other ways to spread the ties: lattices, sorted designs, pairs with two inputs swapped.
