# Estimating accuracy from the weights

> Look up equal-compute tests, controls and approximation failures by topic.

[Held ARC comparison](arc.md) · [All experiments and replay instructions](../evidence.md) · [Variance](../findings/variance.md) · [Hybrid](../angles/hybrid.md)

| Topic | Verdict | Plan → result | Commit | Main observation |
|---|---|---:|---|---|
| `gap-control` | refuted | 27 → 102 | `63583711` | An extra gate correction failed to improve on a secant approximation at the same task. |
| `winner-recheck` | mixed | 123 → 244 | `f0f2677e` | Rechecking suspicious winners fixes many errors in a selected region. A lattice sampler remains stronger overall. |
| `gate-warning` | mixed | 260 → 425 | `fd09ca98` | A gate-based warning misses too many cases. A simpler five-point secant test is competitive. |
| `rank-elimination` | supported | 1383 → 1495 | `dcfc389c` | Integrate over the latest of the top three inputs through ReLU switches and all nine rival margins. |
| `gap-budget` | supported | 1380 → 1549 | `97e73445` | Following the narrower rank gap wins at low arithmetic budgets. Approximation error dominates later. |
| `rank-refinement` | supported | 1502 → 1675 | `a6194a12` | Refining every rank beats independent sampling at nine budgets on the six familiar networks. |
| `gap-time` | supported | 1560 → 1750 | `595ba83f` | A faster gap method beats warm float64 sampling at four budgets on every base. Precision and setup matter. |
| `strong-sampling` | mixed | 1683 → 1809 | `0aeafc66` | Rank refinement transfers to 192 ordinary models. Individual wins can reverse with budget. |
| `gap-bias` | mixed | 1814 → 1951 | `bcc1c82d` | Straight gaps reduce high-budget bias. The pooled arithmetic advantage does not guarantee a wall-time win. |
| `triangle-area` | supported | 1756 → 1974 | `3f841d90` | Integrating over two moving inputs helps near ties. Much of the low-budget gain on six bases is a mean offset. |
| `closing-rivals` | supported | 1960 → 2086 | `73f14dd2` | Tracking every rival beats warm float32 sampling at seven budgets on six known networks. One budget transfers to 192 new networks at both noise levels. |
| `centerline-transfer` | mixed | 1980 → 2100 | `6dcac19d` | Live integration lost on time. Sharing prefixes beat warm float32 iid at all four budgets on three cohorts. Equal-mass cuts stayed competitive. |
| `conditional-payoff` | supported | 2121 → 2168 | `853d9295` | [Variation at fixed label](../findings/variance.md) rose from 12% to 66% of variance removed by averaging the last of the three leaders. |
| `arc-starts` | mixed | 2213 → 2311 | `d6107e3f` | Prepared 192 unselected ordinary starts and 48 with a changed warmup. Some local optimizer checks missed an absolute tolerance. |
| `stock-drift` | mixed | 2574 → 2698 | `f1a333b8` | Adam moments matched for identical gradients in 128 checks. Rounding changes ReLU derivatives. After 16,384 updates stock and grouped training differed on 10.73% of choices across 16 starts. |
| `arc-audit` | supported | 2215 → 2322 | `e212b183` | An independent solver confirmed interval endpoints. A [hybrid](../angles/hybrid.md) improved on intervals at equal arithmetic on familiar learners. |
| `stochastic-shadow` | mixed | 2217 → 2323 | `4441b4c8` | Projecting individual input effects can beat sampling conditional on three values. Integrating over those values erased the gain. |
| `arc-cost` | supported | 2295 → 2410 | `e98d0172` | In the time used by the rival sweep at 115.2M operations, fresh and banked sampling processed 100,832 and 126,944 inputs. Arithmetic alone grants 40,000. |
| `arc-fast` | mixed | 2417 → 2538 | `32557d07` | The [accelerated hybrid](../angles/hybrid.md#what-wins-on-a-cpu) beat warm fresh sampling, tied the precomputed bank within uncertainty and lost to more shared points. |
| `fourth-threat` | supported | 2339 → 2427 | `5d7bddf3` | After compressing ranks below fourth, removing the fifth output accounted for 81–91% of the net bias. The fifth margin carried only 9–14% of gross switches. |
| `shadow-pairs` | supported | 2340 → 2445 | `8ee6c025` | Analytic pair projections reduced conditional MSE by 64–65%. The refined whole-model product still cost 118–140 times iid risk on 24 development copies. |
| `projection-nodes` | mixed | 2568 → 2685 | `97df273a` | Refining both upper gaps cut quadrature MSE 97% on 18 copies. State projection error barely changed. The best rule still had 58 times the MSE of equal-cost iid. |
| `latin-payoff` | mixed | 2443 → 2545 | `76450121` | Stratifying offsets retained 84% of within-cell variance on five final zoo models. The theoretical minimum at fixed groupings was 81%. |
| `arc-grid-risk` | mixed | 2544 → 2642 | `4255a803` | Measured response profiles predicted pooled variance within 1.6% for four grids. Upper coordinates carried 93% of the leading reduction. |
| `symbolic-suffix` | supported | 2656 → 2778 | `90474428` | [Integrating the entire decision region](symbolic.md) beat unweighted counts on 40 four-input edits. At ten inputs the remaining prefix cost overwhelmed the gain. |
| `adjoint-probit` | mixed | 2708 → 2826 | `b3cc5d38` | A local Gaussian margin explained only 10–15% of success variance at fixed leaders. A paired correction still cost 3.9 times iid risk at matched arithmetic. |
| `margin-backward` | mixed | 2810 → 2881 | `d172cce9` | Keeping two directions beat six by 2.96 times, but an earlier piecewise approximation was more accurate and sampling was cheaper. |
| `blind-spot` | supported | 3026 → 3028 | `f1cb312b` | Carrying the [arrival order and signs of four leading values](../angles/leaders.md) lets a calculation from the weights rank finished networks at r .88 on the registered 96 and .73 on all 192. Covariance propagation gets −.23 and −.18. |
| `few-orders` | refuted | 3032 → 3033 | `40f4d21f` | No short list of arrival orders holds the errors. Half of them need 24% of the 720 three-place orders, and a network’s own pattern at 32,768 updates has r .38 with the one at its end. |
| `noise-advice` | supported | 3043 → 3045 | `5ba5776c` | A first note deduced from the weights, shorter than they are, gives the accuracy of noisy copies as well as sampling 5,138 inputs in the median of 24 new networks, 601 in the worst. ARC’s example 2,860. An answer costs .71 of a forward pass, a note 4e9. |
| `sharper-note` | supported | 3064 → 3069 | `221a35a5` | A sharper note, as long as the weights, errs by .0018 in the median of 16 new networks and is worth 38,733 sampled inputs, 14,138 at least. ARC’s example 19,220. An answer costs two forward passes. The calculation behind it errs by .0009 on 24 clean networks, .0062 before. |
| `note-in-training` | supported | 3065 → 3067 | `3c3b1257` | [A note kept while the network trains](../angles/note.md#can-it-be-kept-during-training), for .8 of the work of the training, has 1.23 times the squared error of one written afterwards on 10 new networks. Left alone since half time it has 5 times. |
| `pure-note` | supported | 3094 → 3098 | `5730006a` | A note for a tenth of ARC’s training is worth 38,914 sampled inputs in the median of 16 new networks, 10,715 on ten trained a million steps and 20,788 on ARC’s example. The calculation behind it holds no number fitted to a true accuracy and errs by .0008 on 24 clean networks, where the two fitted shares give .0028. It has not converged in its points a cell. |
| `own-bends` | supported | 3111 → 3112 | `b35a4be1` | [One note for every noise level](../angles/note.md), written for a 27th of ARC’s training, errs less than the earlier one on each of 34 new networks at each of four levels. At .002 it is worth 95,248 sampled inputs in the median of 24, 20,984 on ten trained a million steps and 24,805 on ARC’s example. The calculation behind it keeps the undecided switches of a group, converges in its points and errs by .00008 on the 24 clean networks. |
| `tie-lines` | mixed | 3119 → 3120 | `aa8a8023` | [Reading next to ties](../angles/reading.md). For the same arithmetic one reading has .052 of the squared error of independent samples on 24 new networks and .043 on ten trained a million steps. Notes cover all 432 weights. Twelve of thirteen predictions held. For a gain of the recurrent matrix a note only matched the earlier one. |
| `gain-read` | supported | 3123 → 3124 | `fc36ffd5` | The same test on other networks after the repair of that gain. One reading has .088 and .051 of sampling’s squared error. [Notes](../angles/note.md) are worth 108,144 sampled inputs at noise .002 in the median of 24 and 6 million at .0005. Twelve of fourteen predictions held. Without 11% of its bends a reading errs 3.5 and not 4 times as much, and on eight fragile networks notes only match the earlier ones at noise .004. |

[Conditional predictions for each placement](competition.md) test which rival matters.
