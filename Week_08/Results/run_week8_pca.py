"""Week 8 workshop: PCA on the BBC Voices dialect table (Sections 1-3 of the notebook).

Run from the workshop folder (it needs dialect_maps.py and the csv files):
    cd Week_08/Workshop && PYTHONPATH=. python run_week8_pca.py <output-folder>
"""
import sys, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dialect_maps import plot_map, plot_rgb_map

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
bbc = pd.read_csv("bbc_voices.csv", index_col="area")

def fix_signs(e):
    b = np.abs(e).argmax(axis=0)
    return e * np.sign(e[b, np.arange(e.shape[1])])

def pca(X):
    n = X.shape[0]
    Xc = X - X.mean(axis=0)              # 1. centre
    C = Xc.T @ Xc / (n - 1)              # 2. covariance matrix
    ev, V = np.linalg.eigh(C)            # 3. eigenvalues / eigenvectors
    o = np.argsort(ev)[::-1]
    ev, V = ev[o], fix_signs(V[:, o])
    return ev, V, Xc @ V                 # 4. scores

ev, V, Z = pca(bbc.values)
names = [f"PC{k+1}" for k in range(len(ev))]
scores = pd.DataFrame(Z, index=bbc.index, columns=names)
loadings = pd.DataFrame(V, index=bbc.columns, columns=names)
frac = ev / ev.sum()

print("fraction of variance, PC1-PC5 (%):", np.round(frac[:5] * 100, 1))
print("PC1+PC2 together (%):", round(frac[:2].sum() * 100, 1))
print("components for 50%:", int(np.searchsorted(np.cumsum(frac), 0.5) + 1),
      " for 80%:", int(np.searchsorted(np.cumsum(frac), 0.8) + 1))
for pc in ["PC1", "PC2", "PC3"]:
    c = loadings[pc].sort_values()
    print(f"{pc} most negative words:", list(c.index[:6]))
    print(f"{pc} most positive words:", list(c.index[::-1][:6]))

fig, ax = plt.subplots(1, 3, figsize=(13, 6))
for i, pc in enumerate(["PC1", "PC2", "PC3"]):
    plot_map(scores[pc], ax=ax[i], title=f"{pc} ({frac[i]*100:.1f}% of variance)")
plt.tight_layout(); plt.savefig(f"{out}/pc1_pc2_pc3_maps.png", dpi=100, bbox_inches="tight"); plt.close("all")
plot_rgb_map(scores[["PC1", "PC2", "PC3"]], title="PC1, PC2, PC3 as red, green, blue")
plt.savefig(f"{out}/pc123_rgb_map.png", dpi=100, bbox_inches="tight")
