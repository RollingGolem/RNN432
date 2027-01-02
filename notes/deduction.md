# Can the accuracy be deduced without running an input?

**Yes, over a range of budgets.** On 600 new networks the calculation beat equal-work i.i.d. sampling at every doubling through 26,630 passes. At 52,296 the two were level within uncertainty. Giving sampling 1.4 times as many draws for skipping ReLU zeros still leaves clear wins at 1,776 and 26,630 passes.

| Size n | Mean passes | Mean bias | RMS error | MSE / i.i.d. | / sparse | Worst / i.i.d. |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1,023.6 | +.000577 | .006999 | .534 [.476, .598] | .747 | 4.96 |
| 1,024 | 1,776.3 | +.000825 | .005236 | .518 [.457, .584] | .726 | 5.32 |
| 2,048 | 4,060.3 | +.000016 | .004058 | .712 [.626, .806] | .997 | 11.78 |
| 4,096 | 6,985.5 | +.000094 | .003357 | .838 [.729, .961] | 1.174 | 9.61 |
| 8,192 | 13,583.5 | −.000089 | .002294 | .761 [.648, .884] | 1.065 | 9.59 |
| 16,384 | 26,629.9 | −.000146 | .001473 | .615 [.541, .691] | .862 | 4.99 |
| 32,768 | 52,296.2 | +.000146 | .001344 | 1.006 [.899, 1.122] | 1.409 | 13.41 |
| 65,536 | 103,701.6 | +.000477 | .001198 | 1.584 [1.433, 1.754] | 2.218 | 16.73 |
| 131,072 | 205,842.7 | +.000331 | .001082 | 2.564 [2.289, 2.877] | 3.589 | 36.70 |
| 262,144 | 409,651.7 | +.000355 | .001039 | 4.710 [4.204, 5.271] | 6.593 | 56.04 |
| 524,288 | 816,099.8 | +.000218 | .001023 | 9.089 [8.017, 10.360] | 12.725 | 144.15 |

`uv run score.py accuracy --fresh 600 --long 120 --seed 1798960000 --step 2 --through 524288`

480 networks trained for 131,072 updates and 120 for 1,048,576. Bias is estimated minus measured accuracy. Brackets give pointwise 95% intervals resampling networks. Only the benchmark runs inputs, 2³² per network. Each weight-dependent product, division or square root counts toward the 2,880 operations per pass. GPU sampling is faster in wall time.

The order sums change with size. Across 214 sizes the dense ratio first exceeded one at 38,105 passes and last fell below one at 54,396. Sparse wins were intermittent through 30,243 passes. The sweep used n = round(512 k / 9) for k from 9 to 72, 76 to 576 by fours, 600 to 1,056 by 24 and 1,152 to 9,216 by doubling.

The 120 long runs alone gave .543 dense and .760 sparse at 25,743 passes. A disjoint `--fresh 60 --long 12 --seed 1798950000` gave .275 dense at 1,750 passes and .656 at 26,264.

## What travels through the network

1. **Orders.** [The calculation](../az/cones.py) sums over signs and ranks. The positive count is binomial. A group of 720 permutations puts any three ranks at every ordered triple of places once. Smaller sums balance pairs. The joint law of all ranks is approximate. No inputs or ties are drawn and nothing is fitted to accuracies.
2. **Spacings.** With at least two positives, call the largest two M and S and the positive part of third T. Opening the smaller of M − S and S − T by g adds 2g to M and g to S. This spacing and nine others span the cone. Independent exponentials normalized by their sum give uniform shares on a simplex. Integrating out radius gives the Gaussian weight ‖x‖⁻¹⁰ there. Approximate it by a quadratic. The scales use one-dimensional normal integrals tabulated numerically once, without network weights.
3. **Prefixes.** The [kernel](../az/cones.cpp) carries each unit as a linear form in sums of spacings. Until the later of the close pair arrives, opening the gap just shifts the other leading spacings. Both answers and gap ranges share this prefix. Split the ratio of the gap to the sum of the other spacings at its first quartile in exponential units. Switch projections match the mean ratio within each range. Margin integrals use the range boundaries. Sharing prefixes and products saves 37% on ARC's six at n = 1,024.
4. **Switches.** Keep a form or zero it when one side supplies at least 90% of the absolute drive. Otherwise project its ReLU onto the spacings. For drive z·e, the coefficient of eᵢ is zᵢ E[eᵢ 1{z·e > 0}]. The positive and negative terms race as exponential waiting times. Repeating a phase gives this moment. Two repeats give the quadratic integral of a rival winning. Clip to available mass and treat the nine rivals as conditionally independent.
5. **Refinement.** With a full group of paired orders (n = 4,096), also partition the nine background spacings by order. Project them onto two gamma sums, keeping the mean and as much variance as the order allows. Their relative share has a full beta law with standard deviation at least .099. The gap now splits at the 1/8 and 1/2 quantiles, starting when the first leader arrives. At smaller sizes compare the leading margins on 20 whole cones with and without restoring variance lost at switches. Refine early if the RMS change exceeds their spread divided by √20.

## Limits and what did not work

* RMS error levels off near .001. More orders leave errors from grouping spacings, projecting switches and approximating the joint score law. Opposite errors cancel in mean bias.
* Splitting Gaussians at influential switches lost the order constraints. On ARC's six the RMS error was .549 at 18,647 passes and .402 at 2.35 million.
* The [Sobol bands](../az/sheet.py) used for advice draw background directions and narrow ranges of height. They are outside this comparison.
