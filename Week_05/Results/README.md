# Week 5 lab: run results

Neural networks in PyTorch on a noisy XOR dataset (100 points, four Gaussian clouds).
Every exercise in [`Week_05_nns_in_pytorch.ipynb`](../Lab/Week_05_nns_in_pytorch.ipynb) was run top to bottom.
`run_lab5.py` does this (see its docstring), `outputs.txt` is the full printed output and `figures/` holds every plot.

All networks use the same loss (summed empirical logistic loss), learning rate 0.001 and 10,000 full-batch gradient-descent updates.

## Results

| Model | Parameters | Final loss | Mistakes (of 100) |
|---|---|---|---|
| Affine classifier (Lab 4 model) | 3 | 69.308 | 47 |
| 2 hidden neurons, original seed 94 | 9 | 69.308 | 47 |
| 2 hidden neurons, best of 5 seeds (seed 1) | 9 | 24.280 | 12 |
| Lecture's hand-built 2-neuron score, abs(x1 - x2) - 1/2 | 9 | 54.071 | 8 |
| 100 hidden neurons, best of 5 seeds (seed 1) | 401 | 3.932 | 1 |
| Two hidden layers (5 and 7), seed 0 | 65 | 2.650 | 1 |
| Extra: the 5-7 network with the ReLUs removed, seed 0 | 65 | 69.308 | 47 |

### Five initialisations of the 2-neuron network

| Seed | Final loss | Mistakes |
|---|---|---|
| 0 | 52.712 | 28 |
| 1 | 24.280 | 12 |
| 2 | 39.353 | 27 |
| 3 | 24.284 | 12 |
| 4 | 36.118 | 25 |

Five initialisations of the 100-neuron network all end with 1 mistake (losses 3.93 to 4.38).

## What the runs show

- **XOR is not linearly separable.** The affine model barely reduces the loss (69.3147 to 69.3083) and ends at 47 mistakes, about a coin flip.
- **A 2-neuron ReLU network can solve XOR, but gradient descent can get stuck.** With the original seed it ends with nearly the same loss and mistakes as the straight line. The lecture's hand-built network with the same architecture has a lower loss (54.07), so the fitted parameters were not a global minimum. Restarting from other seeds gives losses from 24.3 to 52.7.
- **Lower loss does not always mean fewer mistakes.** Seed 1 has loss 24.28 and 12 mistakes, while the hand-built score has loss 54.07 and only 8 mistakes. Loss rewards confidence, and the mistake count only uses the sign of the score.
- **Width and depth help.** 100 hidden neurons, or two hidden layers of 5 and 7, reach 1 mistake.
- **The nonlinearity is essential.** With the ReLUs removed, the 5-7 network collapses to one affine map and reproduces the straight-line result exactly (loss 69.308, 47 mistakes).
- A perfect fit on this training sample does not show good performance on unseen data.

## Figures

| File | What it shows |
|---|---|
| `01_data_four_clouds.png` | the XOR dataset |
| `02`, `03` | affine model: loss and mistakes, boundaries |
| `04`, `05` | affine vs the 2-neuron network: curves, boundaries after 1, 100 and 10,000 updates |
| `06` | the lecture's hand-built network vs the fitted one |
| `07`, `08` | five initialisations of the 2-neuron network |
| `09`, `10` | five initialisations of the 100-neuron network |
| `11`, `12` | width comparison: curves, boundaries |
| `13`, `14` | three architectures with seed 0: curves, boundaries |
| `15_extra_no_relu_collapses_to_line.png` | the 5-7 network without ReLU |
