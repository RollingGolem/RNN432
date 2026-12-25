"""usage: run.py OUT EXPERIMENT [NAME=VALUE ...]   Run one experiment of this study on a GPU, from the repository root. Files go to OUT.

Settings are the capital names an experiment reads with globals().get, such as N=8 for a quick look."""
import ast
import sys
from pathlib import Path

here = Path(__file__).parent
sys.path[:0] = [".", str(here)]
out, name, *settings = sys.argv[1:]
Path(out).mkdir(parents=True, exist_ok=True)
space = {"__name__": "__main__", "OUT": out} | {k: ast.literal_eval(v) for k, v in (s.split("=", 1) for s in settings)}
exec(compile((here / f"{name}.py").read_text(), name, "exec"), space)
