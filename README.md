# Mini production ML system: customer churn (working reference)

This is an AI-assisted implementation reference for learning, review and adaptation, not a certified student-authored submission. No genuine-data model results or artifacts were generated in the authoring environment. Confirm the academic policy, understand and adapt the work, and write the final report yourself.

## Dataset and problem

UCI Iranian Churn (2020), https://doi.org/10.24432/C5JW3Z, CC BY 4.0. Download from https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset and extract `Customer Churn.csv` into `data/raw/`. UCI describes 3,150 customer records, first nine months of features and churn outcome at month 12. No timestamp per row; grouped stratified splits (approximately 60/20/20) are used for cross-sectional evaluation, not temporal generalization. Verify file headers, raw rows, and category domains before relying on the implementation. Identical feature vectors are kept together as a conservative leakage precaution; this does not prove entity-level deduplication. Generated record IDs are source-row identifiers, not actual customer IDs. Status and customer value are omitted conservatively; age is redundant with age group. The remaining ten features are explicitly listed in `src/data_pipeline.py`. The CSV may contain the ordinal charge code 10 despite UCI describing a maximum of 9; inspect actual source rather than silently changing the code.

## Quickstart

Use Python 3.13 (authoring environment: 3.13.5). From project root on Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
New-Item -ItemType Directory -Force data/raw
```

Download and extract the official dataset as described above. Then run:

```powershell
python -m src.train --input "data/raw/Customer Churn.csv"
python -m src.evaluate
python -m serving.predict_batch --input data/processed/unseen.csv --output artifacts/predictions.csv
python -m serving.benchmark --input data/processed/unseen.csv --repeats 5
python -m pytest -q
```

Linux/macOS: use `python3.13 -m venv .venv` and `source .venv/bin/activate`; create the raw directory with `mkdir -p data/raw`. The test commands and application commands are the same.

Training writes `data/processed/{train,validation,test,unseen}.csv`, two serialized pipelines and `artifacts/metadata.json` (split audit, data checksum, selection, thresholds). The fitted preprocessing is embedded in each pipeline. The selected model minimizes validation cost (ties favor logistic); test evaluation is separate. The relative cost assumption is FN=5 and FP=1, not measured financial loss. Threshold grid is fixed prior to test use. Average precision (AP) is used as PR-AUC summary; Recall@Precision=0.5 is a test-curve diagnostic, not a threshold used in deployment. F1-macro gives both classes equal importance. Weighted RF scores are not calibrated probabilities. Use test metrics once after locking decisions; do not revise model choices based on test results.

## Serving contract

Input CSV: `record_id` plus exactly the ten features listed in `FEATURES`, with no target. Empty feature cells are imputed; missing columns, duplicate IDs, nonnumeric or nonfinite inputs, negative/nonintegral values and invalid known category codes are rejected. Valid unseen category levels use encoder `handle_unknown=ignore`; large finite nonnegative numeric outliers are scored but should trigger monitoring investigation. Output: `record_id,churn_score,churn_prediction,model`. Vectorized inference loads a fitted artifact once per job. CLI exits 0 on success, 2 for bad input, 3 for artifact/scoring/output failure. Output is replaced atomically only on success. If output already exists, consumers must check the exit status and job-specific filename to avoid using stale predictions. Retry or route to manual retention review, not fake predictions. Load joblib only from your trusted training process.

The benchmark launches a new CLI process for each repetition and includes startup, artifact loading, validation, inference and writing; throughput = successful records / successful elapsed seconds. It is not production-cluster performance. All synthetic fixture tests are for software correctness only; their model scores are not real-data evidence. Pinned versions match the available authoring environment; fresh Windows installation remains to be checked.

## Report and repository

Use the provided report template as a study aid. Replace all placeholders with independently reviewed text and real outputs. Capture evaluation JSON, PR plot, benchmark JSON, and test results. Validate a clean clone. Upload reviewed code, requirements, README and trained artifacts to your public repository; confirm no secrets or private data are included. Public dataset attribution is mandatory. Add the actual public URL to title page and Section 6 of the report; use the official filename and submit only the PDF to LMS.
