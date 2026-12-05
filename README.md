# FaultSense demo (Mizan AI for Qarar Claims Services)

A Streamlit app that runs one accident case through four steps:

| Step | What it shows | AI component |
|---|---|---|
| 1. Intake | Chat, case details, checklist with the missing contact flagged and a callback scheduled | None |
| 2. Evidence | Statement and case data turned into 8 structured fields, each with its source | None (rule-based) |
| 3. Fault recommendation | One of the five allowed splits, calibrated confidence, band and routing, the facts that drove it | **Real supervised model** |
| 4. Draft report | Templated narrative citing an (illustrative) traffic article; approver can approve, edit, reject or escalate; audit trail | **Mocked LLM** (labelled) |

Extra tabs: **What-if** (change any fact, or load a vague statement) and **Model card** (rows, features, algorithm, performance, limits, CSV download).
The interface switches between English and Arabic from the sidebar.

## Files

- `app.py`: the Streamlit app
- `model.py`: synthetic data generator and model (run `python model.py` to print the metrics)
- `i18n.py`: all interface text in English and Arabic
- `assets/`: two synthetic photos of the rear bumper
- `requirements.txt`, `.streamlit/config.toml`

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Get a public link (Streamlit Community Cloud, free)

1. Create a new GitHub repository (it can be private) and upload every file and folder in this package, including `.streamlit/` and `assets/`.
2. Go to share.streamlit.io and sign in with GitHub.
3. Click **Create app**, choose the repository, branch `main`, main file `app.py`, then **Deploy**.
4. After 1 to 2 minutes you get a link like `https://<name>.streamlit.app`. Put that link in your submission.

Replit alternative: create a Python Repl, upload the files, and set the run command to
`streamlit run app.py --server.port 8080 --server.address 0.0.0.0`.

## Model facts (seed 42)

- 600 synthetic cases; 480 to train, 120 to test
- 8 features: collision type, impact point on A, signal for A, signal for B, A moving, B moving, lane change by, speeding by (each can be "unknown")
- Labels: rule-based traffic logic, with 10% moved one step (assessor disagreement) and 12% vague rows
- Gradient boosting (150 trees, depth 3) with 5-fold sigmoid calibration (scikit-learn)
- Test results: exact accuracy 82%, macro F1 0.75, within one step 92%, accuracy in the High band 95%
- Demo case: Party A 0% / Party B 100%, confidence 0.84, High band
- Vague statement: confidence 0.44, Low band, routed to a senior assessor; Approve is disabled

All people, data and traffic articles are fictional.
