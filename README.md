# Assignment 02 — Propeller ANN Surrogate

A neural-network surrogate for the Wageningen B-series propeller polynomials, plus two open-water optimization tasks (fixed diameter and optimal diameter). Three activation functions (ReLU, Sigmoid, Tanh) tuned via Gaussian-Process Bayesian optimization, validated with K=10-fold cross-validation, and an optimizer comparison (Adam, SGD, RMSprop).

**Author:** Arghya Kamol Roy
**Matrikel-Nr.:** 225200984
**Course:** Application of Machine Learning to Practical Ship Hydromechanics Problems

---

## Files

| File | Description |
|------|-------------|
| `ex02.ipynb` | **Main report notebook** (full report with sections, K-fold CV, LR-aware loss plot) |
| `Ct.dat`, `Cq.dat` | Wageningen B-series polynomial coefficients (input data) |
| `wageningen.dat` | Auto-generated 10 000-row dataset (written by Phase 1) |
| `scaler_X.pkl`, `scaler_y.pkl` | Persisted `StandardScaler` objects |
| `best_prop_model_{relu,sigmoid,tanh}.pth` | Trained model weights (written after Phase 4) |
| `requirement.txt` | Pinned dependency list |

---

## Python version

**Python 3.14.4** (64-bit).

> Tested only on Python 3.14.4. Earlier 3.10–3.13 should also work, but versions of `torch`, `scikit-learn` and `scikit-optimize` may need to be relaxed accordingly.

---

## Library versions

The notebook was developed and run with the following library versions:

| Library | Version | Purpose |
|---------|---------|---------|
| `numpy` | 2.4.4 | array math |
| `pandas` | 3.0.3 | dataset assembly + CSV I/O |
| `torch` | 2.12.0+cpu | neural network + optimizers |
| `scikit-learn` | 1.8.0 | `StandardScaler`, `train_test_split`, `KFold` |
| `scikit-optimize` | 0.10.2 | `gp_minimize` (Bayesian optimisation) |
| `scipy` | 1.17.1 | `root_scalar` (Brent's method) for Tasks 1 & 2 |
| `matplotlib` | 3.10.9 | plotting |
| `joblib` | 1.5.3 | persisting the fitted scalers |
| `ipykernel` | 7.2.0 | Jupyter kernel |

A CPU build of PyTorch is sufficient (the dataset is only 10 000 samples). A CUDA build can be substituted with no code changes — the notebook auto-detects GPU.

---

## Installation

### Option A — Reproduce the exact environment (recommended)

```bash
# 1. enter the assignment folder
cd assignment2

# 2. create a virtual environment with Python 3.14
python -m venv venv

# 3. activate it
#    Windows (PowerShell):
.\venv\Scripts\Activate.ps1
#    Windows (cmd):
.\venv\Scripts\activate.bat
#    Linux / macOS:
source venv/bin/activate

# 4. upgrade pip
python -m pip install --upgrade pip

# 5. install pinned dependencies
pip install -r requirement.txt

# 6. install Jupyter kernel
pip install ipykernel
python -m ipykernel install --user --name=venv --display-name="Python (venv)"
```

### Option B — Manual install (if `requirement.txt` is unavailable)

```bash
python -m venv venv
# activate as above
python -m pip install --upgrade pip
pip install numpy==2.4.4 pandas==3.0.3 torch==2.12.0 scikit-learn==1.8.0 ^
    scikit-optimize==0.10.2 scipy==1.17.1 matplotlib==3.10.9 joblib==1.5.3 ^
    ipykernel==7.2.0 jupyter
python -m ipykernel install --user --name=venv --display-name="Python (venv)"
```

Drop the `==X.Y.Z` pins to install latest compatible versions (at the cost of possible API drift).

### Option C — GPU build of PyTorch (optional)

Replace the `torch` line in Option B with the CUDA wheel that matches your toolkit, for example:

```bash
pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cu121
```

---

## Running the notebook

1. Launch Jupyter (or open the folder in VS Code):

   ```bash
   jupyter notebook ex02_v5.ipynb
   ```

   In VS Code: open the folder → open `ex02_v5.ipynb` → select kernel **"Python (venv)"**.

2. **Run all cells top-to-bottom.** Expected wall-clock:

   | Hardware | Time |
   |----------|------|
   | CPU (modern laptop) | ~45–90 min (Phase 4.4 GP + Phase 4.5 K=10 CV dominate) |
   | NVIDIA GPU | ~10–20 min |

   To shrink runtime, set `USE_KFOLD_P4 = False` at the top of Phase 0; the deployable model training and Phases 4.6–4.9 are unaffected.

---

## Expected outputs

After a clean top-to-bottom run the notebook produces:

- **Console:** Best GP hyperparameters per activation, 10 fold validation losses + mean ± std, Task 1 / Task 2 optima, optimizer-comparison final losses.
- **Files written:**
  - `wageningen.dat`
  - `scaler_X.pkl`, `scaler_y.pkl`
  - `best_prop_model_{relu,sigmoid,tanh}.pth`
- **Figures inline in the notebook:**
  - Figure 1 a/b/c — GP convergence summaries (per activation)
  - Figure 2 — Train + val loss with twin-axis learning rate, LR-drop events marked
  - Figure 2b — K=10-fold CV box plot + mean±std bar
  - Figure 3 a/b/c — ANN vs Wageningen sanity check at four pitch ratios
  - Figure 4 — Task 1 efficiency vs P/D (three activations)
  - Figure 5 — Task 2 efficiency and diameter vs P/D
  - Figure 6 — Validation loss vs epoch by optimizer (ReLU)
  - Figure 7 — Final-loss bar chart by optimizer

---

## Reproducibility notes

- `SEED = 42` is applied to NumPy and PyTorch at the top of the notebook.
- Stochastic effects in GP initialisation and weight init may still cause numerical values to differ by a few percent between runs, but the ordering and qualitative conclusions are stable.
- K-fold splits are seeded (`random_state=SEED` in `KFold`) → 10 folds are deterministic.

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `ImportError: No module named skopt` | Confirm the **Python (venv)** kernel is selected (not system Python). |
| `OSError: Ct.dat not found` | Run the notebook from the `assignment2` folder, not from inside `venv`. |
| Training extremely slow | Reduce `N_CALLS` from 10 to 5 in Phase 4.4, or set `USE_KFOLD_P4 = False`. |
| Out-of-memory on GPU | Reduce `num_neurons` upper bound from 500 to 256 in `search_space`. |
| `scikit-optimize` deprecation warnings | Harmless on `skopt` 0.10.x; suppressed by `warnings.filterwarnings('ignore')` in Phase 0. |
