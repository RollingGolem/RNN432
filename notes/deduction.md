# Can the accuracy be deduced without running an input?

**Yes on these networks.** At 8,192 bands the squared error is 29% of sampling's at the same work. At 524,288 bands it is 12.4%. No step runs at an individual input or tie.

| Bands | Work in forward passes | RMS error in accuracy | Squared error over sampling's | Worst network |
|---:|---:|---:|---:|---:|
| 512 | 1,600 | .005148 | .452 [.370, .547] | 1.59 |
| 2,048 | 6,500 | .002426 | .405 [.309, .516] | 1.71 |
| 8,192 | 26,000 | .001030 | .293 [.238, .348] | .80 |
| 32,768 | 100,000 | .000473 | .246 [.202, .294] | .85 |
| 131,072 | 410,000 | .000207 | .189 [.156, .224] | .61 |
| 524,288 | 1,700,000 | .000084 | .124 [.107, .142] | .30 |

Eight scrambles on 60 unseen networks, 48 trained for 131,072 updates and 12 for 1,048,576. Brackets give 95% intervals resampling networks. Work counts multiply-adds. Sampling still takes less wall time.

`uv run score.py accuracy --fresh 60 --long 12 --seed 1798871165 --through 524288`

## How the sheet works

1. **Keep the gap and height free.** Of first–second and second–third, take the closer pair. Set its later member aside. Subtract the mean of the remaining nine and divide by the length of the residuals to get a direction v. In those units the nine values are v + h and the later one is y. A common shift moves both leaders and the eight background values together. Even the first step works over a range of heights.
2. **Choose a band.** For a fixed direction the pair stays closest over an interval of y − h. Inside it the right answer changes on one diagonal. Take the whole interval and a band of heights of the earlier member. Successive band edges grow by 0.5% in magnitude on either side of zero. [The sampler](../az/sheet.py) chooses orders, directions and bands, correcting for how often they are drawn. It sends the band edges to the kernel and discards the chosen height.
3. **Cut at switches.** Each unit is a plane a + b h + c y until its next switch. Neighbouring planes agree on the switch line, so a flip only adds multiples of one plane to later units. If the switches change order across the band, [the kernel](../az/sheet.cu) cuts the polygons directly. Both attempts count.
4. **Integrate the mistakes.** Clip each side of the diagonal by the nine rival scores. For fixed places, x = 3h and y are two standard normals divided by the length of eight more, all independent. Their density is 4 / (π (1 + x² + y²)⁵). The integral is a sum over polygon edges. No interior points are needed.

## What did not work

* Leaving both leaders free over a broad sheet with the other eight fixed creates too many polygons, especially for early arrivals. Even with a common shift, 10% bands lose to sampling on ARC's six.
* Drawing the far ends of the gap less often saves little work and increases variance.
* Fixing the gap and averaging over the other directions gives 2.6 to 2.8 times sampling's squared error on these 60. Nine fixed gaps still cost too much.
* Means and covariances lose which switches open together. Keeping only the order of the top four also misses too much.
