"""Multiply-adds of the calculation and of a note, in forward passes of the network (2,880). Counted from the tables, unused nodes included."""
import calc, note
def value(K, N, last):
    e = calc.width(K); total = 0
    for t in range(10):
        child, par, table, share, f0, x, f1, w, which, *_ = calc.ways(t, K, last if t == 9 else N); nodes = len(child) * w.shape[1]; total += nodes * (16 * e + 5 * 16 * 16 * 2 + (16 * e + 16 * 16 if t < 9 else 16 * 16 * 9 + 16 * 81 + 700)) + len(which) * (2 * 16**3 + 16 * e * e + 256 * e if t < 9 else 0)
    return total / 2880
cheap, full = value(*note.CHEAP), value(4, 512, 1024); train = lambda updates: updates * 1024 * 3
print(f"one value: three leaders {cheap:.1e} passes, four {full:.1e}. a note: 32 slopes at four times a value, 64 values, 4 values with four leaders: {(32 * 4 + 64) * cheap + 4 * full:.1e}")
print(f"training, batches of 1,024 at three passes an input: {train(131072):.1e} for 131,072 updates, {train(2**20):.1e} for ARC's 1,048,576. one answer from a note: {note.ROWS * 256 / 2880:.2f}")
