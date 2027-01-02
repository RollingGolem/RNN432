# Can short advice replace sampling?

Advice is at most 1,728 bytes, the size of the weights. It gives the accuracy after any small change of the 432 weights for 2.4 forward passes. We have two kinds.

| Worth in sampled inputs, median of 12 unseen networks | noise .0005 | .001 | .002 | .004 |
|---|---:|---:|---:|---:|
| `az.advice`, deduced from the weights | 2,600,000 | 500,000 | 57,000 | 5,200 |
| `az.note`, fitted to 4,096 noisy copies | 4,900,000 | 930,000 | 92,000 | 9,000 |
| On ARC's six: deduced | 860,000 | 110,000 | 14,000 | 1,300 |
| fitted | 1,200,000 | 210,000 | 16,000 | 2,900 |

Both cost under 1e8 passes to write, a 31st of training. Only the first follows the rules. The second is there to compare with.

## How deduced advice works

1. [Deduction](deduction.md) gives, in each of many cells, by how much the right answer leads its three strongest rivals and how each lead moves with every weight.
2. So the loss after any change is known without the changed network: it is the share of cells where a lead is gone.
3. That is squeezed into 16 directions of weight space with 32 folds and coded in 1.7 kB.

`advice.estimate` also spends more work if you have it, and mixes in cells of the changed network. At noise .002 that had .13, .86 and 4.3 times sampling's squared error for 8e3, 6e4 and 9e5 passes.

## What we learned

* **Few directions matter.** In ARC's example nine tenths of the damage go through five units. What counts is how hard the network's usual activity drives each unit.
* **Training moves the network, not its weak spots.** Directions found halfway through training still hold 97% of what matters at the end.

## What limits it

* **Room.** For the fitted note twice the bytes give .83 of the error, four times sharper readings only .96.
* **More compute does not help enough.** ARC wants advice that makes an estimate better the more you spend. Ours falls behind sampling above 1e5 passes.
* **Large changes.** At noise .004 the accuracy falls by 6 points and both kinds are weak.

## What did not work

* Learning slopes during training and keeping the advice up to date. It costs more than writing it anew and is worse.
* Directions alone for the 16 input weights and for scaling all recurrent weights. Both need numbers of their own.
