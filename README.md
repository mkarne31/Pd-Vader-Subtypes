# PD VaDER Subtypes

Sex-aware deep generative subtyping of Parkinson's disease progression using PPMI.
CMU Generative AI for Biomedicine, Fall 2026.

## Question
Are VaDER progression subtypes of Parkinson's disease equally reliable for men and women, does a sex-conditioned VaDER help, and do subtypes differ in molecular biomarkers?

## Repository layout
```
src/data/    Data lead: loading and merging PPMI tables
src/model/   Modeling lead: VaDER (vader.py)
src/eval/    Evaluation lead: metrics, baselines, plots
notebooks/   experiments
figures/     plots for reports
data/        PPMI files, LOCAL ONLY (blocked by .gitignore)
```

## Setup
```bash
pip install -r requirements.txt
python src/model/demo_fake_data.py
```

## ⚠️ Data rule
PPMI data must never be committed, pushed, or uploaded anywhere (PPMI Data Use Agreement).
So the data is kept in  it in `data/` on our device and  `git status` is run before every commit.

## Team
| Member | Role |
|---|---|
| Vikram Mani | Data lead |
| Meilin Scott| Modeling lead |
| Maitreyee Karne | Evaluation lead |
