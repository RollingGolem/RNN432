# Can a short note replace sampling?

> Yes, up to tens of thousands of samples. A note computed from a network's weights alone gives the accuracy of its noisy copies.
> It takes 1.7 kB, the size of the weights, and an answer costs two forward passes. On 16 new networks the median note errs by .0018, as good as
> sampling 38,733 inputs, and the worst is as good as 14,138 (**R**). On ARC's example it errs by .0019.
> It can be kept while the network trains, for .8 of the work of the training, at 1.23 times the squared error of a note written afterwards (**R**).
> The calculation behind it errs by .0009 on clean networks (**R**). Run on its own it is far dearer than sampling.

**Status:** active

Sharper note: [output](../../runs/0b1132909459b528/result.txt) · [plan](../../runs/0b1132909459b528/plan.txt) · [calculation](../../runs/0b1132909459b528/curve.py) · [note](../../runs/0b1132909459b528/sharp.py) · [replay](../../runs/0b1132909459b528/run.sh)
In training: [output](../../runs/8f514a5b0de170d1/result.txt) · [plan](../../runs/8f514a5b0de170d1/plan.txt) · [replay](../../runs/8f514a5b0de170d1/run.sh)
First note: [output](../../runs/d7583415b3a6bbb9/result.txt) · [plan](../../runs/d7583415b3a6bbb9/plan.txt) · [calculation](../../runs/d7583415b3a6bbb9/calc.py) · [replay](../../runs/d7583415b3a6bbb9/run.sh)

ARC [asks for advice](../prior-work.md) about a network that is deduced from its weights, takes no more room than they do, can be built alongside training and lets
a cheap estimate match sampling. The question here is the test it suggests, noise on every weight. **R** marks predictions registered before networks were scored,
once. On new networks they had not been seen before. ARC's own networks also served to develop the notes.

## How good is a note?

A note is worth as many sampled inputs as would err as much. Noise of sd .002 on every weight. Medians with the lowest and highest network.

| Networks | Copies lose | r with the truth | rms error | Worth, inputs | First note |
|---|---:|---:|---:|---:|---:|
| 16 new (**R**) | .018 | .987 [.981, .998] | .0018 [.0009, .0032] | 38,733 [14,138, 186,531] | 10,019 on 8 of them |
| ARC's example (**R**) | .031 | .996 | .0019 | 19,220 | 2,860 |
| ARC's five other networks (**R**) | .085 | .986 [.976, .994] | .0053 [.0024, .0061] | 5,536 [4,574, 15,332] | 746 |

On the same copies its squared error is .154 [.095, .206] of the first note's, one quadratic in eight directions (**R**).

## How is it written?

1. [Calculate](#what-must-the-calculation-carry) the accuracy of 768 noisy copies from their weights and its slope in every weight, with three leaders.
2. Find the 12 directions along which these slopes vary. Each is a mix of receivers, 16 units and 10 answers, times a mix of eight activity patterns.
3. Fit 32 folds in them, level + slope · y − Σ height · √(1 + (fold · y + place)²). A boundary of the network that shifts costs in proportion to the shift.
4. Round to 1,728 bytes, with more bits where numbers are large. Set level and slope by the best reading of 24 other copies.

## Can it be kept during training?

Yes. Ten new networks on ARC's whole recipe, every note from 384 slopes (**R**):

| Note on the finished network | Squared error | rms error | Worth, inputs |
|---|---:|---:|---:|
| Written after training | 1 | .0045 | 6,503 [1,452, 34,709] |
| Kept during the second half | 1.23 [1.16, 1.58] | .0051 | 5,101 [1,786, 28,392] |
| Left alone since half time | 5.0 [2.1, 10.3] | .0108 | 1,252 [199, 18,973] |

* **Training moves the network, not what is fragile in it.** In the second half the weights move 20 times as far as the noise. Twelve directions found at half time still
  hold 97 to 99% of how the slope varies at the end (exploratory, three networks).
* **Old slopes count if they are placed right.** Late in training a network bounces inside a narrow valley that moves slowly. So each slope is placed relative to a
  running average of the weights over 16,384 updates, and fades over 100,000.
* **It is there on the way.** At three quarters of training, on half the slopes, it is as good as at the end (**R**).
* A first round of ten networks found 3 wild notes in 30. The fit was repaired before the round shown.

## What must the calculation carry?

With the [order and signs](leaders.md) of four leading values alone it errs by .044 on 24 networks. A term for every lower input brings .017, splitting groups by how
close neighbouring leaders are .007 (**R**). Even low inputs leave a jolt, and closeness puts bends on borders. What the summary's curves still miss is the leftover:

| Reading of 24 new networks (**R**) | rms error | Forward passes |
|---|---:|---:|
| Leftover carried as noise | .0062 | 3.5e8 |
| Leftover dropped | .0026 | 8e7 |
| Best reading | **.0009** | 9e7 |

* **The leftover is not noise.** As noise it blurs decisions that the network makes sharply. The truth lies between the first two on 23 of 24 (**R**).
* **The best reading** drops it, adds .35 of the step from three leaders to four and takes off .03 · √(what three leaders lose when theirs is noise). These two shares were
  fitted to the true accuracy of 86 earlier networks. Nothing else is fitted to a truth.
* **It follows single copies.** On 24 noisy copies of ARC's example it errs by .0006, with the leftover as noise by .0014 (**R**).

## What does a note say?

Get right how hard the network's usual activity drives each unit. The strongest directions each push a fixed mix of units by that one pattern.

* In ARC's example 90% of the calculated damage goes through five units, the [comparators and the running maximum](../findings/circuit.md). The calculation was not
  told. [Noise put on single rows](../findings/noise.md) shows the same.
* On the real networks the sixteenth of the noise that changes these drives does .68 [.48, .86] of the damage, a random sixteenth .03. In ARC's example the five
  drives, of 256 numbers, do .60 (exploratory).

## Where does it stop?

* **Above its worth sampling wins.** With the work of one best reading sampling errs by .00002. The calculation pays only because one note answers any number of questions.
* **Writing is dear.** A note costs 6e9 forward passes, ARC's full training 3e9. Kept during training, on fewer slopes, it costs 2.7e9.
* **Fragile networks.** Where the noise costs 8 points or more, notes err by about .005.
* **One noise level.** A note serves the noise it was written for.
* **Fixed points stand for the input values.** The network never runs on them. Every step starts from the summaries of the groups.

## What is open

* The floor. From copy to copy three leaders leave .001 to .003, four .0005 to .001. Four times the room for the note gains little (exploratory).
* A note for every noise level, kept from the first update and changed in place, and other sizes of network.
