# What can change a network's accuracy after x updates?

> Mostly the learning rate. ARC's recipe takes 1,048,576 updates to get where a better schedule gets in 65,536.
> For smooth schedules one sum over the updates predicts mean error until accuracy nears 90%. There a wall begins that no rate we tried removes.
> Of 39 other changes only an identity matrix added at birth lifts the average by 2 points. Most only change which networks win.
> One number describes the average network. Its error times the usual gap between its two highest scores stays at .33.

[What decides a single network](fate.md) is a separate question. Raw output: `git show ace2997f:runs/e625c7435a252c11/result.txt`.
Results marked **R** were registered and scored once on fresh starts. Error means one minus accuracy, averaged over starts.

## How far does the learning rate go?

Rise over 5% of the updates to a peak, then fall in a straight line to zero. 64 starts per cell, 100 from 65,536 on.

| Updates | ARC's recipe, stopped there and cooled | Best schedule found | Same peak as ARC, .01 |
|---:|---:|---:|---:|
| 2,048 | .398 | .783, peak .03 | .649 |
| 4,096 | .504 | .837, peak .03 | .719 |
| 8,192 | .636 | .875, peak .03 | .793 |
| 16,384 | .795 | .893, peak .03 | .837 |
| 32,768 | .856 | .908, peak .03 | .866 |
| 65,536 | .885 | .918, peak .02 | .891 |
| 131,072 | .900 | .927, peak .02 | .915 |
| 262,144 | .911 | .936, peak .02 | .926 |
| 1,048,576 | .920 | | |

The spread between networks shrinks as well, from .045 to .024 at 16,384.
The way down does not matter. From a peak of .04 a straight line, a cosine, a square and a cube all end at .919 to .921 at 65,536 updates (96 starts), though
the share of updates below rate .003 runs from .07 to .40.

## One clock for smooth schedules

Reduce a schedule that ends at zero to one sum over its updates t = 1 to x, `clock = sum of rate^1.3 (t / x)^-.45`. Mean error is close to
clock^−.35. An early update counts more than a late one at the same rate. The first sixth of training is worth about three times any later sixth.

| Test on fresh starts | Explained share of log error | Miss in accuracy |
|---|---:|---:|
| **R** 100 random schedules, power 1.4 and no timing | .917 | .019 |
| The same 100 with timing, fitted on 105 other schedules | .986 | .010 |
| **R** 56 harder schedules without jumps, budgets to 65,536 | .948 | .011 |
| **R** 49 harder schedules with sudden jumps | .13 | .030 |
| Number of updates alone, on the first 100 | .54 | .048 |

By their registered bars the first test is mixed, since it also claimed to beat the plain sum of rates (misses .125 and .131), and the second is
refuted (.95 and .90 were asked). So this is a good approximation with two limits.

**A sudden rise breaks a network.** 96 networks kept at rate .001 were heated to .03 and cooled slowly.

| Rise to .03 | never heated | in one update | over 16 | over 64 | over 1,024 |
|---|---:|---:|---:|---:|---:|
| Accuracy at the end | .802 | .798 | .887 | .897 | .894 |
| Same with Adam remembering 100 updates instead of 1,000 | | .895 | .902 | .901 | .901 |

After a sudden rise Adam still divides by the small gradients of the cold period, and some weight moves over 4 rates per update instead of .7. Raise
the rate over 64 updates or more.

**Near 90% the clock stops ruling.** For the schedules in the first table error is close to .529 updates^−.335 peak^−.461 up to 32,768 updates. **R** That
was to hold within 20% in at least 7 of 9 cells at 65,536 to 262,144 updates, with at least .94 at 262,144 and peak .03. It held in 5 and gave .934.
A peak of .01 stays on the curve. Hotter schedules end near .93 whatever the peak, and even their best quarter improves only as updates^−.13 to −.19.

The reason shows when networks continue at constant rates. The table gives the fall of log error per million updates, cooled for 1,024 before testing.

| Error | .35-.20 | .20-.16 | .16-.13 | .13-.11 | .11-.09 |
|---|---:|---:|---:|---:|---:|
| Rate .0025 | 20 | 10 | 4 | 5 | 2 |
| Rate .005 | 37 | 15 | 6 | 4 | 2 |
| Rate .01 | 89 | 30 | 13 | 4 | 3 |
| Rate .02 | 123 | 78 | 32 | 11 | 4 |

* **Above 13% error learning is a walk.** Its speed goes as rate^1.06 [.97, 1.12] and error^2.8 [2.5, 3.0]. **Below, the rate matters little**, as rate^.23 [.13, .42].
* **The recurrent matrix keeps most of the time.** Halve the steps of one matrix for life and a network of age 65,536 stands where the clock puts it at .57 of
  the distance for the recurrent matrix, .85 for the input and .86 for the readout. All three halved give .51.

## Is noise the engine or the cost?

The cost, except at the very start. Fix the scale Adam divides by at its value for 1,024 rows and change only how many rows are averaged into
a step. The mean step stays and the noise around it changes. 256 networks get 8,192 more updates at rate .01, are cooled and compared with 1,024 rows.

| From age | Noise x2 | x1.4 | x.7 | x.5 |
|---:|---:|---:|---:|---:|
| 4,096 | +.003 [−.002, .008] | +.006 | −.003 | −.009 [−.013, −.004] |
| 16,384 | −.010 [−.013, −.007] | −.004 | +.004 | +.007 [.006, .008] |
| 65,536 | −.021 [−.022, −.019] | −.008 | +.005 | +.008 [.008, .009] |

So learning is a walk along the average gradient. It is not the drift that minibatch noise [causes in theory](../prior-work.md) along a floor of equally
good networks, whose speed would grow with the square of the rate.

* **Heat costs accuracy only while it lasts.** Cooling at 16,384 lifts accuracy by .044 (**R**), and going back up loses it again.
* **Tolerance is grown.** A network of ARC's recipe falls from .795 to .502 when suddenly held at .02. One raised at that rate is ahead of its twin.

## What do other changes do?

51 versions of the recipe on the same 96 starts, judged near 65,536 on averaged weights. "Same winners" is the correlation across starts with
the unchanged recipe. The unchanged recipe on other data gives .33, so most changes deal the winners again completely.

| Change | Average | Same winners |
|---|---:|---:|
| Rate x.1, x.25, x.5, x2, x4 | −.186, −.067, −.021, +.023, +.019 | .15, .14, .44, .18, .16 |
| Warmup over 64, 1,024, 4,096, 65,536 updates instead of 16,384 | +.027, +.021, +.016, −.035 | .26, .17, .24, .24 |
| Identity matrix added to the recurrent weights at birth, half or whole | +.022, +.025 | .07, −.12 |
| 22 other births: scale, sign, distribution, orthogonal, copies | −.003 to +.015 | −.27 to .25 |
| Momentum 0, .5, .95, .99 instead of .9 | −.031, +.001, −.001, −.000 | .10, .15, .29, .23 |
| Memory of squared gradients .9, .99, .9999 instead of .999 | +.004, +.006, +.008 | .11, .01, .59 |
| Epsilon 1e-5, 1e-4, 1e-3 instead of 1e-8 | +.003, −.000, +.005 | .56, .31, −.02 |
| Weight decay 0, .03, .3 instead of .001 | +.002, −.009, −.121 | .82, .60, −.04 |
| Label smoothing .05, .2 | −.002, −.036 | .10, .09 |

An interval is about ±.01, and with 51 tries lone effects near .015 may be chance.

**On top of a good schedule little is left.** With peak .03 and 16,384 updates (.890, 128 starts) half an identity adds .008 [.001, .015] and a whole one costs
.010, so a hot start already does most of their work. Momentum, memory, smoothing and decay stay within .005. A quarter of the batch costs .028 [.021, .035].
Four times the batch with peak .06 adds .014 [.008, .020]. At 65,536 updates (.917, 96 starts) that is gone and nothing adds more than .008.

## One number describes the average network

| Age | Error | Median gap between the two highest scores | Product |
|---:|---:|---:|---:|
| 8,192 | .364 | .9 | .33 |
| 65,536 | .115 | 2.9 | .33 |
| 1,048,576 | .080 | 4.2 | .34 |

The product stays within 10% of .33 in all 46 versions of the recipe that leave the scores free, while their error runs from .098 to .311. Label smoothing (.17
to .21) and strong weight decay (.23) break it by holding the scores down. Across networks of one age error and gap correlate at −.9. This is calibration.
Cross-entropy settles the scale of the scores where doubt equals error, and doubt lives near ties. The scale follows accuracy and does not drive it.

## What is open

* Why error falls as about the cube root of the clock, and why early updates count more.
* What the wall near 93% is made of. Neither the peak, the way down, repeated cooling, the batch nor the start moves it by a point.
