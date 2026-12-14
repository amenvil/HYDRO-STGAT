# Hydro-STGAT

Companion code for *Hydro-STGAT: A physics-informed spatio-temporal graph attention network for natural and managed streamflow forecasting in regulated river basins*, by Alberto Mena and colleagues.

Hydro-STGAT predicts streamflow across 140 connected water bodies in the Júcar River Basin, Spain. Notebook 01 evaluates daily naturalized streamflow against a conceptual model. Notebook 02 transfers the natural model to regulated conditions using estimated water demand, monthly gauge records and RREA simulation outputs. The regulated model produces daily estimates; its observational evaluation uses monthly records at nine gauges.

## Data and checkpoints

[Dataset DOI listed for this project](https://doi.org/10.5281/zenodo.23882217). The following inventory gives the exact filenames expected by the notebooks. Relative paths below are resolved from the Jupyter kernel's working directory. Run `from pathlib import Path; print(Path.cwd())` to identify it.

| Purpose | Files required |
| --- | --- |
| Evaluate the selected daily natural model | `dataset_PI_STGAT_lagged.npz`, `metadata_PI_STGAT_lagged.json`, `best_natural_model.pt` |
| Evaluate the final regulated model | `dataset_PI_STGAT_regulated.npz`, `metadata_PI_STGAT_regulated.json`, `best_natural_model.pt`, `best_regulated_model.pt` |


## Evaluate the trained models

Use a Jupyter kernel with Python, PyTorch, PyTorch Geometric, NumPy, pandas, Matplotlib, SciPy and scikit-learn. Start each notebook with a fresh kernel. The notebooks contain training cells that write checkpoints; select the evaluation cells below when reproducing published predictions.

### 01 · Natural regime

Open `01_natural_regime_training.ipynb`. Run the imports and the definition of `PISTGATLagged` under **Fine-Tuning: Random Search**. In the later block that defines `DIR_LAGGED` and `evaluate_lagged()`, set `DIR_LAGGED` to the directory containing the three natural-model files, then execute the configuration and function definitions. To evaluate the selected checkpoint without starting the search or the baseline comparison, run:

```python
pred, ref, routing, velocity = evaluate_lagged()
obs = ref.to_numpy(dtype=np.float64)
sim = pred.to_numpy(dtype=np.float64)
valid = np.isfinite(obs) & np.isfinite(sim)
obs, sim = obs[valid], sim[valid]
print("Daily test pairs:", obs.size)
print("Pooled test NSE:", 1 - np.sum((sim - obs)**2) / np.sum((obs - obs.mean())**2))
```

The checkpoint stores both `config` and `model_state_dict`, including the routing tensor and learned lag weights.

### 02 · Regulated regime

Open `02_regulated_transfer_learning.ipynb`. Run sections 1–9 through the cell defining `forward_month`. Continue at **12. Test set evaluation**, which loads `best_regulated_modelo.pt` into the accumulated-flow model. Skip phase 1 and phase 2 training for this workflow. The Figure 11 cells use the same model and monthly forward function as the regulated hydrographs.

The stored monthly targets and predictions are on the log1p scale. Applying `expm1` gives monthly mean discharge in hm³/day. Multiply by the number of days in the month for volume in hm³. Table 5 scores monthly mean discharge per gauge; Figures 9–11 use monthly volumes for regulated flows.

## Model and training settings

| Setting | Manuscript configuration |
| --- | --- |
| Encoder | GRU with 32 hidden units and one layer; two graph-attention heads; 12 static attributes concatenated before the runoff regressor |
| Natural accumulation | A non-negative local runoff estimate and learned weights over 31 lag classes are combined with the fixed routing tensor |
| Regulated accumulation | The model starts from accumulated natural flow, routes upstream regulation changes, caps local withdrawals at available flow, and applies a bounded reservoir factor to the remainder |
| Monthly loss | MSE on log1p monthly mean discharge; weights 1.0 for gauges and 0.05 for RREA |
| Regulated phase 1 | Natural branch frozen; regulation module trained for 25 epochs at a learning rate of 0.001 |
| Final regulated fine-tuning | Initialized from v2, respectively.
| Regulated split | Training January 1981–December 2012; validation January 2013–December 2016; nominal test January 2017–December 2020. Test gauges cover the first 21 months |

## License and contact

Code license: MIT (see `LICENSE`). For data reuse, consult the terms of the Zenodo record.

Alberto Mena · amenvil@upv.es
