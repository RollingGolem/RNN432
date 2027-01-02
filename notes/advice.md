# Can short advice predict the effect of changing the weights?

**Yes on both tests.** [The advice](../az/advice.py) is written from W alone. Neither writing nor reading it runs a network on an input. Nothing is fitted to measured accuracies or to changed copies.

| Change | Short prediction worth | 6,500 passes | 105,000 | 420,000 | 840,000 | Final worth |
|---|---:|---:|---:|---:|---:|---:|
| Noise .0005 | 3,637,000 | .002 | .015 | .028 | .036 | 27,088,000 |
| Noise .001 | 746,000 | .012 | .046 | .059 | .057 | 19,168,000 |
| Noise .002 | 82,600 | .069 | .114 | .132 | .103 | 10,521,000 |
| Noise .004 | 7,100 | .288 | .247 | .239 | .174 | 5,460,000 |
| One weight +.02 | 260,000 | .020 | .058 | .062 | .055 | 17,502,000 |

Worth is the median number of independent samples needed for the same squared error. The four middle columns give squared error over sampling's at the same measured work per change. Writing is charged separately. Each of 12 unseen networks trained for 131,072 updates gets 128 changes per noise level (independent normal noise on all weights) and 432 single-weight edits.

The longest note used 1,726 bytes of 1,728. Writing took at most 85.3 million passes of the 3 billion allowed. A single read including setup averaged 19 passes, or 2.5 per change in batches of 128.

`uv run score.py advice --fresh --seed 1798872262 --single --truth 67108864 --passes 2048 8192 32768 131072 524288 1048576`

With 1,048,576 training updates, the short prediction at noise .002 was worth 10,875 samples. At 103,000 passes it was worth 461,429, with .230 times sampling's squared error. Writing took at most 95.8 million passes.

`uv run score.py advice --fresh --long 12 --seed 1798871213 --single --passes 8192 131072`

## How it works

1. **Short prediction.** In many cells of W, calculate how far the right answer leads its strongest rivals and how those leads move with every weight. The loss after a change is estimated by how many leads would disappear. Encode that response with 16 directions and 32 folds.
2. **What repeats.** [Integrate over height and gap](deduction.md) for W on 2,097,152 bands. At each smaller budget, keep how far 16 groups of bands miss this estimate. At each doubling, pairwise averages of the previous sixteen groups give the first eight. A signed byte per new group takes 104 bytes in all.
3. **More work.** For a requested change d, integrate W + d on the same groups. Subtract their stored errors, discounted when many new mistakes are expected. Combine this with the short prediction according to the groups' spread and how much the encoding missed. At the full size, just integrate W + d.

## Limits

The first refinement can be worse than the short prediction. At noise .002 the RMS error went from .001216 to .001269 at 1,663 passes, then fell to .000120 at 841,000. The uncertainty estimates are approximate. The advice is specific to one set of weights.

## What did not work

* Measuring spread from just the last few doublings gives too much weight to noisy refinements.
* Four times as many leads per change cost more without a consistent gain. Updating advice during training cost more than writing it afresh.
