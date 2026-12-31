# Can a short note replace sampling?

> Yes, up to thousands of samples. A note computed from a network's weights alone gives the accuracy of its noisy copies.
> It takes 1.6 kB, less than the weights, and an answer costs .71 of a forward pass. On 24 new networks the median note is as good as
> sampling 5,138 inputs and the worst 601 (**R**). On ARC's example it is 2,860.
> No input is run and nothing is fitted to the truth. Writing a note costs as much as ARC's full training run. Above its worth sampling wins.

**Status:** active

[Raw output](../../runs/d7583415b3a6bbb9/result.txt) · [Plan](../../runs/d7583415b3a6bbb9/plan.txt) · [Calculation](../../runs/d7583415b3a6bbb9/calc.py) · [Note](../../runs/d7583415b3a6bbb9/note.py) · [Replay](../../runs/d7583415b3a6bbb9/run.sh)

ARC [asks for advice](../prior-work.md) about a network that is deduced from its weights, takes no more room than they do and lets a cheap estimate match
sampling. The question here is the test it suggests, noise on every weight. **R** marks eight predictions registered before 24 fresh networks on ARC's recipe
were scored once. All held.

## How good is a note?

A note is worth as many sampled inputs as would err as much. Medians with the lowest and highest network.

| Noise, sd | Networks | Copies lose | r with the truth | rms error | Worth, inputs | Its average alone |
|---:|---|---:|---:|---:|---:|---:|
| .002 | 24 new (**R**) | .016 | .963 [.888, .989] | .005 | 5,138 [601, 19,067] | 606 |
| .002 | ARC's example (**R**) | .032 | .973 | .005 | 2,860 | 173 |
| .002 | ARC's five other networks (exploratory) | .084 | .921 [.867, .943] | .015 | 746 [356, 6,022] | 190 |
| .004 | 12 new (**R**) | .064 | .946 [.914, .965] | .012 | 1,148 [558, 2,668] | 151 |
| .004 | ARC's example (**R**) | .108 | .960 | .017 | 466 | 39 |

## How is it written?

1. [Calculate](#what-must-the-calculation-carry) the accuracy of 96 noisy copies from their weights, and for 32 of them its slope in every weight.
2. Average slope and curvature over that noise, which makes the best quadratic. The slope at the clean weights is real but fades once other directions move.
3. Keep the slope and the seven strongest directions, for the 256 recurrent weights, at six bits a number.

For recurrent weights moved by d the note answers .1 + scale · exp(slope · d + ½ Σ strength · (direction · d)²). Noise takes every network to chance, .1, in the end.

## What must the calculation carry?

With the [order and signs](leaders.md) of the leading values alone it reads ARC's example 16 points low. Two more things repair that. rms error over the 24 new networks (**R**):

| The summary of a group keeps | Three leaders | Four leaders | ARC's example, four |
|---|---:|---:|---:|
| Order and signs, units a curve through the leaders plus noise | .099 | .044 | −.155 |
| and a term for every lower input | .024 | .017 | −.012 |
| and how close neighbouring leaders are | .015 | **.007** | **−.002** |

* **Even low inputs leave a jolt.** Noise of the same size is no substitute for knowing them, the latest above all.
* **Closeness puts bends on borders.** The network is piecewise linear. Groups split where a leader falls under .8 or .5 of the one above it. This matters most
  where answers hang on small differences of large activities. Four such networks read 6 to 10 points low without the split and 1 to 3 with it (exploratory).
* **It ranks networks.** r is .997 across the 24 (**R**). On the same networks the [earlier version](leaders.md) gets .83 and covariance propagation −.40.
* **It follows single copies.** On 24 noisy copies of ARC's example r is .9997 and the rms error .0013 (**R**).

## What does a note say?

Get right how hard the network's usual activity drives each unit. The strongest directions each push a fixed mix of units by that one pattern.

* In ARC's example 90% of the calculated damage goes through five units, the [comparators and the running maximum](../findings/circuit.md). The calculation was not
  told. [Noise put on single rows](../findings/noise.md) shows the same.
* On the real networks the sixteenth of the noise that changes these drives does .68 [.48, .86] of the damage, a random sixteenth .03. In ARC's example the five
  drives, of 256 numbers, do .60 (exploratory).

## Where does it stop?

* **The level reads low**, by .005 on average and .016 at worst. That is what limits the weakest notes.
* **Fragile networks.** Three of ARC's five others lose 8 to 11 points to the same noise, and there notes are worth 356 to 746.
* **Writing is dear.** A note costs 4e9 forward passes. ARC's full recipe costs 3e9, the training of a new network here 4e8. Sampling with that much work would be
  exact. What the note shows is that nothing had to be sampled.
* **One noise level.** A note serves the noise it was written for.
* **Fixed points stand for the input values.** The network never runs on them. Every step starts from the summaries of the groups.

## What is open

* Answers better than the note's worth. The calculation itself errs by .001 on copies of ARC's example, but costs 3.5e8 passes.
* Whether training can write the note as it goes, and whether the same summary works at other sizes.
