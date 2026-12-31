# Why do some networks end better than others?

> Luck, mostly settled by update 8,192, when accuracy says nothing about it. Heat can undo the bad part.
> It is settled at forks where a single unit takes one of two roles, and it shows as skill at inputs whose largest value comes last.
> Weak networks have units stuck on. One spell of high learning rate frees them and lifts the weakest third by 7 points. The strongest lose nothing.

[What moves the average](levers.md) is a separate question. Networks follow ARC's recipe unless stated. One recipe ends anywhere from 79% to 97%.
"The end" is accuracy at 131,072 updates, which ranks the end of the full 1,048,576 at r .97. Raw output:
`git show ace2997f:runs/e625c7435a252c11/result.txt`. Results marked **R** were registered and scored once on fresh starts.

## When is it settled, and when does it show?

Fork a network onto other data at some age and compare the two ends.

| Age | Settled: r between the two ends | Visible: r of its accuracy then with its end | Accuracy then (sd) |
|---:|---:|---:|---:|
| 0 | .31 [.13, .46] | | |
| 1,024 | .62 [.52, .72] | −.01 | .26 (.03) |
| 2,048 | .75 [.61, .85] | −.12 | .35 (.04) |
| 4,096 | .83 [.74, .90] | −.11 | .47 (.05) |
| 8,192 | .92 [.88, .95], **R** .86 [.79, .91] | .06, **R** .05 [−.09, .18] | .60 (.07) |
| 16,384 | .98 [.97, .99] | .30 | .76 (.05) |
| 32,768 | .99 | .75 | .83 (.04) |

* Destiny keeps [the clock of learning](levers.md#one-clock-for-smooth-schedules), not the count of updates. With a hot schedule of 16,384 updates the end is as
  settled at update 512 (r .86 [.77, .91]) as ARC's networks are at 8,192. Accuracy is then .32 and ranks the end at r −.03.
* Early speed is something else. [The time to 75%](clock.md) ranks the end at r .47 [.01, .71] and accuracy near 16,384 at .28 [−.03, .53].
* Left alone, luck does not wash out. From 32,768 to 1,048,576 the spread between networks stays at .04, and 95% of it is a constant per network on
  top of one common curve.
* Choosing works once luck shows. Grow four networks to 32,768, finish only the best, and it ends at .946 instead of .920 for 9% more
  updates. Choosing at 8,192 gains nothing.

## How is it settled?

Shake 48 networks 24 ways by 1% of each weight and train the copies on the same data. **R** marks 48 fresh networks.

| Shaken at | Networks whose copies part | Undecided share of the variance between networks | Units on two sides per network |
|---:|---:|---:|---:|
| 1,024 | .88 | .34 | 5.8 |
| 2,048 | .62 | .17, **R** .13 | 2.9 |
| 4,096 | .46 | .10 | 2.0 |
| 8,192 | .25 | .05, **R** .03 | .9 |
| 16,384 | .04 | .005 | .2 |
| 32,768 | .00 | .000, **R** .0002 | .0 |

* A fork is a unit choosing. **R** 98% of the variance among copies lies in networks where some unit ends on for shares of inputs more than .1 apart.
* Between forks shakes heal. After 1,024 different shakes of one network at 8,192, later differences keep one to three directions (four networks).
* A fork belongs to the network and its recipe together. From 8,192 on, half the batch size keeps the average and leaves r .62 with the untouched
  twin. A rate higher by a quarter leaves .75, label smoothing of .02 leaves .68. Other data leave .96.

## What does luck buy?

* **The last maximum.** When the largest input comes last there is one step to demote the old leader. The first factor of the differences between
  networks loads 2.7 there and .35 when it comes first (**R**). At 1,048,576 the weakest quarter gets 60% of such inputs right and the strongest 93%.
  The weak ones keep the old runner-up on 31%, the strong on 5%.
* **Units that switch.** A last maximum shuts off 4.1 units in the strongest quarter and 1.9 in the weakest. The share of the answer carried by units
  that are neither always on nor always off ranks accuracy at r .65 [.56, .73] (**R**).
* **Switches thrown by arrival order.** They are all the switching training adds after 8,192, and a calculation from the weights sees luck only if it
  [carries that order](../angles/leaders.md).

## What can change it?

| Change | Largest input last | Accuracy at the end |
|---|---:|---:|
| A quarter of every batch gets its largest input last, for life (**R**) | +.125 [.106, .146] | −.003 [−.011, .004] |
| A designed unit that reads the earlier maximum, at 4,096 | −.01 | −.011 [−.019, −.002] |
| Two such units at 32,768 in the weaker half of 264 networks, judged at 1,048,576 (**R**) | +.074 [.050, .100] | +.012 [.004, .020] |
| Two random units there (**R**) | +.035 [.014, .055] | +.009 [.004, .015] |

* **Practice moves skill around.** Every point gained on last maxima costs 1.0 to 1.6 points on the rest.
* **A late fresh unit helps, whatever it is.** It replaces the unit with the smallest direct vote. Design adds +.003 [−.005, .011]. Raw output:
  `git show c9efaffd:runs/cce4c9e36f235e83/result.txt`.

## Can a settled end be undone?

Yes, by heat. Take networks of age 32,768, when copies on other data end alike at r 1.00. Raise the rate over 512 updates, hold it to 8,192, cool in a straight
line over 24,576 and compare with twins that were only cooled. Thirds are by accuracy before heating.

| Rate held | Change at 65,536 | Poor / middle / rich third | Spread | r with the twin |
|---:|---:|---:|---:|---:|
| none, accuracy | .880 | .831 / .878 / .917 | .042 | |
| .01 | +.004 [.003, .006] | +.009 / +.004 / +.001 | .041 | .97 |
| .02 | +.021 [.018, .025] | +.047 / +.016 / +.001 | .032 | .62 |
| .04 | +.034 [.029, .039] | +.073 / +.028 / +.001 | .021 | .30 |
| **R** .04, 256 fresh networks | +.036 [.031, .040] | +.069 / +.032 / +.005 | .023 from .040 | .41 [.32, .49] |

* **Heat frees stuck units.** At .04 it sets free five or six units per network that were on for at least 95% of inputs, and almost none get stuck (.1).
  A last maximum then shuts off 3.8 units in the poor third instead of 2.1, and 3.7 instead of 3.5 in the rich. Few that did so stop (1 to 5%).
* **That is most of the gain.** Force every gate open on at least 95% of inputs (nine units per network) to stay open, and .31 [.23, .39] of the
  gain is left. The rest comes some other way.
* **Once is enough.** What heat repairs is a cold start. Reheated networks end where networks grown hot from birth do (.914 to .918 at 65,536), and
  those gain nothing from more heat. In 262,144 updates four coolings from .04 give .927 and eight .917 against .935 for one. Networks keep their
  ranks from one cooling to the next (r .89 to 1.00, once .61), so the luck that is left, a spread of .02, is of another kind.

## Can it be read from the weights?

A transformer that ignores the order and scale of units reads R² .04 of the end at 2,048, .11 at 4,096, .27 at 8,192 and .54 at 16,384. More lives barely
help (.25 with 1,000, .27 with 4,960 at 8,192), nor do several ages at once. All 42 traits we could name read .16 at 8,192. Running a cheaper copy
ahead does not replace reading. With an eighth of the batch its end has r .22 with the real one, because the smaller batch deals again.

## What did not turn out to be the cause?

The first three were judged by accuracy over 12,288 to 16,384. Raw outputs: `git show 4dfff473:runs/7733d158f375c081/result.txt`,
`git show 4dfff473:runs/8b1a0958aae58f03/result.txt`, `git show ac862413:runs/b65ca7f530483140/result.txt` and `git show ea866331:runs/fc15c66cf638f8e0/result.txt`.

* **Nine traits at 4,096**, among them loss, weight length, memory, silence and nonlinearity, each pushed by one natural spread at fixed loss. The largest
  effect is −.0033 [−.0042, −.0023], for larger weights. By 8,192 at most .08 of any push is left.
* **Exchanging the units two siblings disagree on.** It moves .415 [.340, .479] of their gap, against .241 for the same units from a sibling that agrees.
  The excess is .149 [.084, .216] of the variance between networks, against a registered half.
* **A compact set of weights** (**R**). Mix the weights of a rich and a poor network in 48 groups. A sum of group effects explains .34 [.26, .45] of the
  differences between mixtures, and the largest single group carries .13 to .32 of the gap.
* **How far above threshold the always-on units sit.** At 8,192 it is the best single trait (r −.25 to −.33). Pushed by 1.5 spreads at fixed loss, 2% is
  left after 256 updates and the end moves by −.0006 [−.0020, .0007].

## What is open

* What the remaining luck is. Networks grown hot still differ by .02 and keep their ranks through more heat.
* What makes a unit take one side of a fork, in terms that carry across starts.
* What carries the 31% of heat's gain that survives with stuck units held.
