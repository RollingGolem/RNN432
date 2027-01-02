# Can failures be estimated that sampling never sees?

Not better than by sampling yet. A network fails at level c if a wrong score leads the right one by c |x|. ARC's six do that with these chances, counted on 2^35 inputs each:

| Level | 0 | 2 | 4 | 6 | 8 | 10 |
|---|---:|---:|---:|---:|---:|---:|
| Median chance | 8e-2 | 1.6e-3 | 1.5e-4 | 1.9e-5 | 4.9e-6 | 1.8e-6 |

`deduce.rare` counts them in the cells of [deduction](deduction.md), without a run. Up to level 6 it has about 2 to 4 times sampling's squared error. At levels 8 and 10 neither gives
a usable number for 9e5 passes. To be of use a method needs an edge that grows as failures get rarer.

## Where the failures are

At ties, as all errors, but of a few kinds that differ by network: all inputs but the largest below zero and the last one second (example, s3), one input much larger than all others (s0, s1, s4),
the top two nearly equal (s2). Noise on the weights moves them to other arrival orders and keeps their kind.

## What did not work

* **Halving cells where the lines say that the network may fail,** and dropping the others. At levels 8 and 10 down to .1 of sampling's squared error, but erratic, and at levels 2 and 4 up to 70
  times as much. 12 or 40 halvings give the same, so what is missing is a way to find the right arrival orders, not smaller cells.
* **Sampling around failures of noisy copies.** Needs 92 times less work than sampling at level 8, but it has to see such failures first, so it breaks the rules. Code at the tag, `az/estimators/modes.py`.
