# Launch post draft

## X / Twitter

I built an AI that predicts when bladder cancer comes back, and then asks "what if this patient had gotten a different treatment?"

T-CRIS: Cox PH + Random Survival Forest + LSTM on real clinical-trial data. 0.87 C-index on held-out patients. Counterfactual treatment curves, and an LLM that explains every prediction in plain English.

Open source. One command to run.

## LinkedIn

**Survival curves that answer "what if?"**

Cancer recurrence isn't a yes/no question. It's *when*, *how often*, and *would a different treatment have changed it*. So I built T-CRIS (Temporal Cancer Recurrence Intelligence System) to answer exactly that.

What it does:
→ Fuses three survival-analysis formats of a classic bladder cancer clinical trial (WLW, extended WLW, Anderson-Gill) into one timeline for 118 patients.
→ Engineers 20+ temporal features: tumour burden, progression velocity, recurrence rate.
→ Trains a statistical, an ML and a deep model side by side: Cox PH (0.85), Random Survival Forest (**0.87 C-index**) and an LSTM.
→ Runs counterfactuals: the same patient under placebo, thiotepa and pyridoxine, with survival curves overlaid.
→ Uses Groq + Llama 3.3 70B to turn hazard ratios into a paragraph a patient can actually read, in about 2 seconds.

All of it ships as a 5-page interactive Streamlit dashboard. Clone it, run `pip install -r requirements.txt && streamlit run dashboard/app.py`, and you're exploring survival curves in under a minute.

Built for research and education. Not a medical device. A serious look at what interpretable, explainable healthcare ML can feel like.

github.com/myselfshravan/project-bcrs

#MachineLearning #SurvivalAnalysis #HealthcareAI #LLM #OpenSource
