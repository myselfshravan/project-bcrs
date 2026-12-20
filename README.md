# T-CRIS: Temporal Cancer Recurrence Intelligence System

**Predict when bladder cancer comes back, compare "what if we'd treated differently", and explain it all in plain English. One dashboard, three model families, a held-out C-index of 0.87.**

T-CRIS fuses three classic clinical-trial formats of the bladder cancer recurrence dataset (WLW, extended WLW and Anderson-Gill) into one patient timeline. It engineers 20+ temporal features from that timeline, then trains a **Cox proportional hazards** model, a **Random Survival Forest** and an **LSTM**, plus a rank-averaged ensemble. A 5-page Streamlit dashboard turns the models into live risk curves, treatment counterfactuals, and Groq-powered (Llama 3.3 70B) patient-friendly explanations and clinical-style reports.

<img width="full" height="1486" alt="image" src="https://github.com/user-attachments/assets/d2e8e343-041d-406c-8efb-f46d7553ce6e" />

## Why it's cool

- **Counterfactual treatment comparison.** Pick a tumour profile, then see predicted recurrence-free survival under placebo, thiotepa and pyridoxine side by side.
- **Multi-format data fusion.** 3 CSVs in 3 survival-analysis layouts become one unified recurrent-event table with 118 patients.
- **Statistical, ML and deep learning in one place.** Cox PH (0.85), RSF (**0.87**) and an LSTM are evaluated on the same held-out split with censoring-aware C-index.
- **An LLM that explains the maths.** Groq turns hazard ratios into a paragraph a patient can read, in about 1 to 2 seconds. Without an API key it falls back gracefully.

## How it works

```mermaid
flowchart LR
  subgraph Data["data/raw"]
    B["bladder.csv<br/>WLW, 85 pts"]
    B1["bladder1.csv<br/>extended WLW, 118 pts"]
    B2["bladder2.csv<br/>Anderson-Gill"]
  end
  B & B1 & B2 --> L["BladderDataLoader<br/>auto-detect + validate"]
  L --> F["DataFusionEngine<br/>unified patient timeline"]
  F --> X["Feature extractors<br/>tumour burden, velocity, recurrence rate"]
  X --> T["train_all_models.py"]
  T --> Cox["Cox PH"] & RSF["Random Survival Forest"] & LSTM["LSTM"]
  Cox & RSF & LSTM --> E["Rank-averaged ensemble"]
  Cox & RSF & LSTM & E --> D["Streamlit dashboard<br/>5 pages"]
  D <--> G["Groq LLM<br/>explanations + reports"]
```

| Dashboard page    | What you get                                                     |
| ----------------- | ---------------------------------------------------------------- |
| Overview          | Cohort stats, treatment arms, recurrence distribution            |
| Survival Analysis | Kaplan-Meier curves by treatment and tumour burden               |
| Predictions       | Per-patient risk score, N-month recurrence probability, AI explanation |
| Counterfactual    | Same patient, three treatments, survival curves overlaid          |
| Model Performance | C-index across Cox, RSF, LSTM and the ensemble                   |

## Quickstart

```bash
git clone https://github.com/myselfshravan/project-bcrs.git && cd project-bcrs
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

streamlit run dashboard/app.py          # dashboard on http://localhost:8501
```

Trained models are committed in `models/`, so the dashboard works right away. Optional steps:

```bash
cp .env.example .env                     # add GROQ_API_KEY for AI explanations
python scripts/train_all_models.py       # retrain (seeded, ~10 s on a laptop)
python scripts/verify_system.py          # 5-point system check
pip install pytest pytest-cov && pytest  # test suite (pipeline + every dashboard page)
```

## Results

Held-out test split (20%, `random_state=42`), censoring-aware concordance index:

| Model                  | C-index |
| ---------------------- | ------- |
| Random Survival Forest | **0.868** |
| Cox PH                 | 0.850   |
| Ensemble (rank-avg)    | 0.795   |
| LSTM (10-epoch baseline) | 0.485 |

The LSTM is a deliberately tiny baseline. See [RESEARCH_COMPARISON.md](RESEARCH_COMPARISON.md) for how T-CRIS compares with the literature.

## Screenshots

<img width="full" height="1462" alt="image" src="https://github.com/user-attachments/assets/e5a42200-2dbb-4095-bdfa-a74753ed95c6" />
<img width="full" height="1342" alt="image" src="https://github.com/user-attachments/assets/b02b9bb6-1537-4cdd-84d8-b20149dbd9ad" />
<img width="full" height="958" alt="image" src="https://github.com/user-attachments/assets/f93b4f9c-603b-4291-a6cf-a4e591be5453" />
<img width="full" height="1562" alt="image" src="https://github.com/user-attachments/assets/d6f8a318-edd4-4c90-aad6-13e219d1bf93" />
<img width="full" height="1386" alt="image" src="https://github.com/user-attachments/assets/53df0c48-eb2d-4084-83fb-d03b0442dbfc" />
<img width="full" height="1304" alt="image" src="https://github.com/user-attachments/assets/ea173767-8baa-42f0-a372-d0c8df3c853c" />

## Tech stack

Python 3.10+, pandas, NumPy, lifelines, scikit-survival, scikit-learn, PyTorch, Streamlit, Plotly, Groq (Llama 3.3 70B), loguru and pydantic-settings.

## Project layout

```
src/tcris/        data loaders, fusion engine, feature extractors, Groq service
scripts/          train_all_models.py, verify_system.py, quick_demo.py
dashboard/app.py  5-page Streamlit app
models/           trained Cox / RSF / LSTM + results.json
notebooks/        complete_analysis.ipynb
tests/            pytest suite (CI runs it on every push)
```

More docs: [START_HERE.md](START_HERE.md), [DEMO_SCRIPT.md](DEMO_SCRIPT.md), [GROQ_AI_INTEGRATION.md](GROQ_AI_INTEGRATION.md), [DEVELOPMENT_GUIDE.md](DEVELOPMENT_GUIDE.md).

> **Research and education only.** T-CRIS is not a medical device and must not be used for clinical decisions.

## The dataset

### Overview

This repository contains the **Bladder Cancer Recurrence Dataset**, which provides detailed information on recurrences of bladder cancer. The dataset originates from a clinical trial comparing different treatments and is widely used for demonstrating methodologies in **recurrent event modeling** and **survival analysis**.

### Dataset Details

#### Columns

| Column        | Description                                              |
|---------------|----------------------------------------------------------|
| **id**        | Unique identifier for each patient                       |
| **treatment** | Treatment received (placebo, pyridoxine B6, or thiotepa) |
| **number**    | Initial count of tumors                                  |
| **size**      | Size (cm) of largest initial tumor                       |
| **recur**     | Total number of recurrences observed                     |
| **start**     | Start time of observation interval                       |
| **stop**      | End time of interval (recurrence or censoring)           |
| **status**    | Event indicator at end of interval                       |
| **rtumor**    | Number of tumors at recurrence                           |
| **rsize**     | Size (cm) of largest tumor at recurrence                 |
| **enum**      | Sequential number of event or observation                |
| **rx**        | Numeric code for treatment                               |
| **event**     | Binary recurrence indicator                              |

#### Dataset Variants

1. **Bladder**: Subset with 85 subjects (thiotepa or placebo arms only), up to 4 recurrences per patient.
2. **Bladder1**: Full dataset with 118 subjects and up to 9 recurrences, including all three treatments.
3. **Bladder2**: Reformatted version of Bladder for Anderson–Gill (AG) analysis.

### Applications

#### Research & Clinical Applications
- **Survival analysis** and **recurrent event modeling**
- **Treatment decision support** with AI-powered explanations
- **Counterfactual analysis** for personalized medicine
- **Risk stratification** for patient monitoring
- Demonstrating **competing risks** and **multi-event** approaches
- Comparing statistical frameworks such as:
  - Wei–Lin–Weissfeld (WLW)
  - Anderson–Gill (AG)

#### Educational Applications
- Teaching **survival analysis** concepts with interactive visualizations
- Demonstrating **AI interpretability** in medical ML
- Training on **clinical decision support systems**
- Learning **multi-format data fusion** techniques
- Understanding **LLM integration** for healthcare

#### Technical Demonstrations
- **Production ML pipelines** for medical data
- **Streamlit dashboard** development patterns
- **Session state management** in interactive apps
- **API integration** (Groq LLM) in healthcare contexts
- **Hybrid statistical-ML-DL** frameworks

### License

This dataset is released under **CC0: Public Domain** and is free to use for any purpose, including research, teaching, and publication.

### Citation

If you use this system in your research, please cite:
```
T-CRIS: Temporal Cancer Recurrence Intelligence System
AI-Powered Bladder Cancer Prediction with Groq LLM Integration
2025
```

### Contributing

This is a complete, presentation-ready project. For questions or issues, please refer to the documentation files listed above.

## License

MIT. See [LICENSE](LICENSE).
