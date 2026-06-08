# WRDS TAQ market-making notebook bundle

This bundle adapts the original LOBSTER notebooks to the downloaded WRDS NYSE TAQ millisecond files.

## Expected project structure

```
project/
├── notebooks/
│   ├── 01_eda_taq.ipynb
│   ├── 02_model_A_fill_taq.ipynb
│   ├── 03_model_B_markout_taq.ipynb
│   └── 04_strategy_performance_taq.ipynb
├── src/
│   ├── __init__.py
│   └── taq_pipeline.py
├── data/
│   └── raw/
│       └── wrds_taq/
│           ├── complete_nbbo/
│           ├── ctm/
│           ├── cqm/
│           └── wct/
├── models/
└── figures/
```

The notebooks require at least `complete_nbbo` and `ctm` downloads. `cqm` and `wct` are optional for EDA and extensions.

## Run order

1. Run your WRDS download script.
2. Copy this bundle into the repository root.
3. Open and run `notebooks/01_eda_taq.ipynb`.
4. Run `notebooks/02_model_A_fill_taq.ipynb`.
5. Run `notebooks/03_model_B_markout_taq.ipynb`.
6. Run `notebooks/04_strategy_performance_taq.ipynb`.

## Required Python packages

```
pip install pandas numpy matplotlib pyarrow scikit-learn scipy
```
