"""Run the Week 5 lab notebook top to bottom and save its output and figures.

Usage:  python run_lab5.py <path-to-Week_05_nns_in_pytorch.ipynb> <output-folder>

Every "YOUR CODE" cell (the ones that raise NotImplementedError) is replaced by the
code from the "Show answer" cell that follows it in the notebook, so the whole
notebook runs without edits. Plots are saved as <output>/cell<N>_<k>.png.
Printed output goes to stdout (see outputs.txt).
"""
import json, re, sys, os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

nb_path, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
cells = json.load(open(nb_path))["cells"]
state = {"cell": 0, "n": 0}

def show(*a, **k):
    state["n"] += 1
    plt.savefig(f"{out}/cell{state['cell']}_{state['n']}.png", dpi=110, bbox_inches="tight")
    plt.close("all")
plt.show = show

def answer_code(i):
    md = "".join(cells[i + 1]["source"])
    return re.search(r"```python\n(.*?)```", md, re.S).group(1)

g = {}
for i, c in enumerate(cells):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    if "NotImplementedError" in src:
        src = answer_code(i)
    state["cell"] = i
    exec(src, g)

# Extra experiment: the 5-7 network with the ReLUs removed (it collapses to a straight line).
state["cell"] = 999
exec('''
t.manual_seed(0)
b1=t.randn(5,requires_grad=True); W1=t.randn(2,5,requires_grad=True); b2=t.randn(7,requires_grad=True)
W2=t.randn(5,7,requires_grad=True); b3=t.randn(1,requires_grad=True); W3=t.randn(7,1,requires_grad=True)
ps=(b1,W1,b2,W2,b3,W3)
def lin_net(x): return ((x@W1+b1)@W2+b2)@W3+b3
for step in range(10000):
    for q in ps: q.grad=None
    L=loss_from_scores(lin_net(X)); L.backward()
    with t.no_grad():
        for q in ps: q.add_(-0.001*q.grad)
sc=lin_net(X)
print("5-7 network WITHOUT ReLU: loss", loss_from_scores(sc).item(), "mistakes", mistakes_from_scores(sc))
plot_boundaries([affine_grid_scores, save_boundary(lin_net(X_grid))],
                ["Affine (straight line)", "5-7 network WITHOUT ReLU"],
                [affine_error_history[-1], mistakes_from_scores(sc)])
''', g)
