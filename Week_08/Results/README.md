# Week 8 workshop: PCA on British dialect words (partial run)

Workshop notebook: `dialect_pca_workshop.ipynb` (course repo, Week_08/Workshop).
The data are 124 postcode areas by 139 words, as percentages from the BBC Voices survey (Grieve et al., 2019, CC BY 4.0).
PCA is only given the table, never any locations.

**Covered so far:** the PCA recipe of Section 2 and Section 3 (centre, covariance matrix, eigendecomposition, scores) on all 139 words, with the first three components drawn on a map.
**Not run yet:** Section 4 (small-sample check and the Twitter comparison) and Section 5 (ICA).

`run_week8_pca.py` reproduces everything here. It needs the workshop folder (`dialect_maps.py` and the csv files), so run it from there:

```bash
cd Week_08/Workshop
PYTHONPATH=. python run_week8_pca.py <output-folder>
```

## Results (see `outputs.txt`)

| Component | Variance explained | Contrast it finds |
|---|---|---|
| PC1 | 27.9% | Scotland vs the rest. Scottish end: *burn*, *wean*, *ned*, *granny*. Southern end: *stream*, *baby*, *chav*, *mate*. |
| PC2 | 15.0% | North of England (Yorkshire, Lancashire) vs the south-east. Northern end: *ginnel*, *mardy*, *pumps*. Southern end: *plimsolls*, *trousers*, *alley*. |
| PC3 | 6.0% | Driven by areas with tiny survey samples: the most extreme scores are the Outer Hebrides (about 2 respondents), Jersey (3) and Kirkwall, Orkney and Caithness (5). It has no tidy geography. |

- PC1 and PC2 together explain 42.9% of the variance.
- 4 components are needed for 50% of the variance and 14 for 80%.
- Neighbouring areas get similar scores even though PCA never sees locations, because nearby people share words.

## Figures

- `figures/01_pc1_pc2_pc3_maps.png`: scores of the first three components on a map
- `figures/02_pc123_rgb_map.png`: PC1, PC2 and PC3 as red, green and blue
