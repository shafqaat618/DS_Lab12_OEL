# Lab 12 – Building and Testing a Streamlit Prediction Website

**Course:** CS-402L Data Science Lab  
**Campus:** Air University Islamabad – Kamra Campus  
**Semester:** CS-VII  
**Lab instructor:** Mustajab Hussain

## 1. Problem definition

**User:** A bicycle rental operator.  
**Decision:** Estimate hourly bicycle rentals and decide whether to prepare for a capacity shortage.  
**Regression output:** Predicted hourly rentals (rentals/hour).  
**Classification cutoff:** 100 or more rentals in an hour is class 1 (capacity alert); below 100 is class 0.

The 100-rental cutoff is a scenario assumption based on the lab handout's example capacity of 100 bicycles. A missed shortage is considered more costly than an unnecessary delivery, so **recall** is selected as the primary classifier metric.

## 2. Dataset and source

Use the UCI Bike Sharing Dataset, hourly file `hour.csv`:

https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset

The training script automatically downloads the public ZIP and extracts `hour.csv` into `data/` if the file is not already present. The target `cnt` is hourly rental count. Inputs include season, year, month, hour, holiday, weekday, working day, weather situation, normalized temperature, feels-like temperature, humidity and wind speed.

The dataset records 2011–2012 bike-sharing observations. Temperature, feels-like temperature, humidity and wind speed are normalized values in the source data. `casual` and `registered` are deliberately excluded because their sum reveals the target `cnt`. Date and record identifiers are also excluded.

## 3. Pandas investigation and cleaning

`train_model.py` reports `df.info()`, missing-value counts, exact duplicate count, and row counts before and after cleaning. The cleaning rule is to remove only exact duplicate rows. Repeated hourly measurements are retained because they can describe different dates and are not automatically erroneous. The script prints training class counts and grouped rental summaries by class and hour.

**Record the actual values printed by your run here:**
- Rows before cleaning: [copy from terminal]
- Exact duplicates removed: [copy from terminal]
- Rows after cleaning: [copy from terminal]
- Missing values: [copy from terminal]
- One observed pattern: [describe the printed mean-rentals-by-hour pattern]

## 4. Split and model methodology

A fixed random seed of 42 is used. The test partition is reserved first (20%); the remaining 80% is split into 60% training and 20% validation overall. The binary class is stratified so both classes appear in each partition. Every model uses the same partitions.

Preprocessing is included in the pipelines. Missing numeric values are imputed with the training median. Logistic Regression and SVM also use StandardScaler. The imputer/scaler are fitted only on training rows through scikit-learn pipelines.

### Regression

Linear Regression estimates `cnt`. Its validation MAE is compared with a baseline that always predicts the training-set median. MAE is reported in rentals/hour.

### Classification

The four models are Logistic Regression, Decision Tree, Random Forest and Support Vector Machine (SVM). Recall is the primary selection metric because missing a real capacity alert is assumed more costly. Precision is also reported to show how many issued alerts are correct. The model with highest validation recall is selected; precision breaks ties.

**After running `python train_model.py`, copy the actual validation results from the terminal or `model/metrics.json`:**

| Classifier | Key settings | Validation recall (primary) | Precision | Trade-off |
|---|---|---:|---:|---|
| Logistic Regression | max_iter=2000, balanced classes, scaled inputs | [run result] | [run result] | Linear boundary; interpretable, may miss nonlinear patterns |
| Decision Tree | max_depth=8, balanced classes | [run result] | [run result] | Easy to explain; can overfit |
| Random Forest | 300 trees, min_samples_leaf=2, balanced classes | [run result] | [run result] | Captures nonlinear patterns; less interpretable |
| SVM | RBF kernel, C=2, balanced classes, scaled inputs | [run result] | [run result] | Flexible boundary; less interpretable and can be slower |

**Selected classifier:** [copy selected model from terminal].  
**Reason:** It achieved the highest validation recall under the chosen error-cost assumption.

## 5. Reserved test results

The script evaluates the selected regression and classification pipelines once on the reserved test partition. It prints and saves:
- Test regression MAE (rentals/hour)
- Test classification recall, precision, F1 and accuracy
- Confusion matrix, with rows = actual class `[0, 1]` and columns = predicted class `[0, 1]`

Copy the actual values from `model/metrics.json` after running the training script. Do not invent or estimate scores.

## 6. Project structure

```text
Lab_12_Streamlit_Bike_Prediction/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── data/
│   └── hour.csv                 # downloaded automatically
└── model/
    ├── models.joblib            # created by training script
    └── metrics.json             # created by training script
```

## 7. Installation and launch

Open a terminal in this project folder and run:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate

python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```

Open the local URL printed in the terminal (normally `http://localhost:8501`). Stop the server with `Ctrl+C`.

## 8. Website behaviour and validation

The visitor enters one set of time and weather measurements in a Streamlit form. The app builds a one-row Pandas DataFrame in the exact training feature order and loads the saved pipelines using `st.cache_resource`. It does not retrain when a visitor clicks Predict.

Input widgets constrain values to their allowed ranges. The app displays the numerical estimate and a separate readable capacity alert, both model names, and a limitation. If the estimate and classifier alert disagree, both remain visible and the app explains that they learned different objectives.

### Three demonstration checks to complete in the browser

Use the app and record the actual values and outputs:

| Test | Example input | Expected behaviour | Actual result |
|---|---|---|---|
| Below cutoff | Use a low-demand hour such as 03:00 with mild weather | Show numerical estimate and separate alert; likely below-cutoff case | [paste screenshot/result] |
| At/above cutoff | Use a busy hour such as 08:00 or 17:00 with favourable weather | Show numerical estimate and separate alert; check whether alert is issued | [paste screenshot/result] |
| Invalid entry | Try a value outside a permitted range (e.g. hour 25) | Widget should prevent the invalid value; no stale prediction should be treated as a new result | [paste screenshot/result] |

Also compare at least one browser prediction with direct Python predictions from the two saved pipelines before rounding.

## 9. Limitation and practical check

The model uses historical 2011–2012 observations and normalized weather values. It may not generalize to current demand, a different city, unusual events or a different fleet size. Staff should check live bookings and actual bicycle availability before arranging extra bicycles.

## 10. Submission checklist

- [ ] Run training successfully and retain actual metrics in `model/metrics.json`.
- [ ] Complete the dataset/Pandas findings and actual scores in this README.
- [ ] Run the Streamlit website locally.
- [ ] Capture three browser screenshots (below cutoff, at/above cutoff, invalid input).
- [ ] Verify browser output against direct Python pipeline predictions.
- [ ] Push the project to `Semester_7/Data_Science_Lab/Lab_12`.
- [ ] Submit the repository link.

Do not commit virtual environments or private data. The generated model files are reproducible; the lab handout says to exclude generated model files from the repository.
