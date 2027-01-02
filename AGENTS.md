Read [README.md](README.md) for the questions, the rules and how to try an idea. Then open only the note of the question you work on.

* **Use the library.** Plain torch loops run these networks at 1 to 3% of what the GPU can do.

  | Need | Call | Speed |
  |---|---|---|
  | True error rates, also of confident errors | `herd.wrong(W, n, seed, levels)` | 5e9 passes a second |
  | New networks on ARC's recipe, also on the way | `herd.train(seeds, end, keep)` | 12 in 3 s |
  | The accuracy and its slopes in all weights, runs the network | `reading.follow(W, reading.ties(lines), slopes=True)` | 20 ms a network |
  | The same without runs | `deduce.accuracy(W, n)`, leads and their slopes `deduce.slopes` | 5 ms a network |
  | Work in forward passes | `reading.counted(f, ...)` | |

* **Slow idea?** Compare its multiply-adds with 3e13 a second. Below 5% the time goes to memory or Python, and one CUDA kernel that does all steps at a point fixes that. One GPU job at a time.
* **Notes** say what is true now, in plain words, on one page. Numbers come from `score.py`.
