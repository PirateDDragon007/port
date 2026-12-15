# Iris Classification: Model Improvement Log

Project: Iris Flower Species Classification (KNN, Linear SVM, Logistic Regression)
Authors: Ishmeet Singh and Aditya Bhardwaj, Manav Rachna University
Log built from: the reference-based PDF report, the Colab script, the presentation (v2) and Iris.csv.
All numbers marked [verified] were re-run on 2026-12-16 using Iris.csv and the final script.

Note: the original reference notebook was not among the files provided. Its own split, k value and
accuracy are therefore not recorded here. Only what is written in your files is logged.

---------------------------------------------------------------------
## SUMMARY: START -> FINAL

| Item                 | Start (reference notebook)        | Stage 1: PDF "New Model"            | Stage 2: Final Colab script            | Stage 3: Presentation v2              |
|----------------------|-----------------------------------|-------------------------------------|----------------------------------------|---------------------------------------|
| Data source          | Iris.csv (with Id column)         | sklearn load_iris (no CSV needed)   | Iris.csv again, Id column dropped      | Iris.csv (150 rows)                   |
| Split                | not given in files                | 75/25, stratified, random_state=21  | same, now with explicit stratify=y     | same, reported as 112 train / 38 test |
| KNN setting          | different (per PDF note)          | k = 5                               | k = 5                                  | k = 5                                 |
| Scaling              | not given                         | StandardScaler, fit on train only   | same, kept as X_train_scaled/X_test_scaled | explained as "leakage control"    |
| Models               | KNN, linear SVM, Logistic Reg.    | same 3 models                       | same 3 models, random_state=21 on LR   | same 3 models                         |
| Evaluation           | accuracy, EDA                     | + confusion matrix, report, 5-fold CV | + comparison table, heatmaps, CV scores | + per-class metrics, fold-by-fold CV |
| Final results        | -                                 | KNN 94.74, SVM 97.37, LR 97.37      | same, [verified]                       | same                                  |

---------------------------------------------------------------------
## STAGE 0: BASELINE (reference notebook)

- 8-page notebook doing EDA and classification on Iris with KNN, linear SVM and Logistic Regression.
- Loaded Iris.csv, which has an `Id` column (a row counter, not a flower measurement).
- The PDF states the reference gave different output because its split and KNN setting differed.
  Exact baseline values are not available to me, so none are claimed.

---------------------------------------------------------------------
## STAGE 1: "NEW MODEL" PDF REPORT (first improved version)

What changed compared with the reference:

1. Reproducible experiment design
   - Split fixed at test_size=0.25, random_state=21 -> 112 train / 38 test rows.
   - stratify=y added, so each species has the same share in train and test (12/13/13 in test).
   - KNN fixed to n_neighbors=5.
   Why it helps: the same numbers come out every run, and no class is under-represented in test.

2. Id column excluded from features
   - Id is a row counter, so using it would leak ordering (rows are sorted by species) into the model.
   - Explicitly removed from X.

3. Portable data loading
   - Switched to load_iris(as_frame=True) with columns renamed to the CSV names, so the notebook
     runs without a local file path.

4. StandardScaler fitted on training data only
   - fit_transform on train, transform on test. Prevents data leakage from the test set.

5. Fuller evaluation than accuracy alone
   - Added confusion matrix and classification report for all three models.
   - Added a side-by-side comparison table and confusion-matrix figures.

6. 5-fold cross-validation inside a pipeline
   - make_pipeline(StandardScaler(), model), so scaling is re-learned inside each fold.
   - Result: more trustworthy than a single 38-row test split.

Stage 1 results (test set, 38 rows):
   KNN (k=5)             94.74%  (36/38)
   Linear SVM            97.37%  (37/38)
   Logistic Regression   97.37%  (37/38)
5-fold CV means: KNN 0.9600, SVM 0.9667, LR 0.9600.

---------------------------------------------------------------------
## STAGE 2: FINAL COLAB SCRIPT (Iris_Classification_Colab.py)

Changes made to turn the PDF experiment into a runnable script:

1. Back to Iris.csv, now with `if "Id" in df.columns: df = df.drop("Id", axis=1)` so it works with or
   without the Id column.
2. `target_names` list defined once and passed as `labels=` to every confusion matrix, which fixes the
   row/column order (setosa, versicolor, virginica) and replaces the dependency on sklearn's iris object.
3. Scaled arrays kept under separate names (X_train_scaled, X_test_scaled) so unscaled data stays available.
4. random_state=21 added to LogisticRegression for full reproducibility (the PDF version had it only in the
   model cell, not in the CV block).
5. Added visual results: seaborn pairplot with histograms, petal length vs width scatter, and a 1x3
   confusion-matrix heatmap figure with a shared layout.
6. Added a results DataFrame ("Model Comparison") with accuracy and correct/total.
7. Cross-validation block rewritten as a loop over a dictionary of models, printing the five fold scores
   and the mean for each. Same Pipeline approach, no leakage.
8. Explanatory print statements after each step and a closing conclusion, so the notebook reads as a report.

Stage 2 results [verified by re-running the script]:
   KNN:  0.9474  confusion [[12 0 0],[0 12 1],[0 1 12]]
   SVM:  0.9737  confusion [[12 0 0],[0 12 1],[0 0 13]]
   LR:   0.9737  confusion [[12 0 0],[0 12 1],[0 0 13]]
   5-fold CV: KNN [0.967 0.967 0.933 0.933 1.0] mean 0.9600
              SVM [0.967 1.0   0.933 0.933 1.0] mean 0.9667
              LR  [0.967 1.0   0.933 0.9   1.0] mean 0.9600

---------------------------------------------------------------------
## STAGE 3: PRESENTATION v2 (reporting improvements)

No model changes. Reporting was extended:
- Dataset-at-a-glance table (mean, std, quartiles) and a data-quality check: 0 missing values and
  1 duplicate row, kept [verified: 1 duplicate].
- Per-species feature means and petal length/width correlation (r = 0.963).
- Per-class precision / recall / F1 table for all three models.
- Where the errors happen: setosa perfect; all mistakes are between versicolor and virginica.
  KNN has 2 errors, SVM 1, LR 1.
- Fold-by-fold CV chart with mean and std (KNN 0.9600 +/- 0.025, SVM 0.9667 +/- 0.030, LR 0.9600 +/- 0.039).
- Conclusions and next steps (tune k and C, non-linear kernels, tree-based baselines, interactive demo).

---------------------------------------------------------------------
## FINAL MODEL

Final pipeline: StandardScaler + Linear SVM (kernel="linear", C=1.0)
- Test accuracy 97.37% (37/38), 5-fold CV 0.9667, the best of the three on both measures.
- Logistic Regression ties on test accuracy (97.37%) but is slightly lower in CV (0.9600).
- KNN (k=5) is lowest: 94.74% test, 0.9600 CV.

---------------------------------------------------------------------
## HONEST NOTES (checks I ran, worth knowing before you present)

1. The gap between models is tiny. 97.37% vs 94.74% is one test flower (37 vs 36 of 38).
   Over 20 different random splits [verified], mean accuracy was KNN 0.9487, SVM 0.9684, LR 0.9513.
   SVM is slightly ahead on average, but the single split with random_state=21 is not strong evidence on its own.

2. Scaling did not help on this split [verified]. Without StandardScaler, all three models scored
   97.37% on the same split; with scaling, KNN dropped to 94.74%. Iris features are all in
   centimetres, so scaling is not required here. Scaling is still good practice and is kept for
   method correctness, but "scaling improved accuracy" would not be a true claim.

3. Most of the improvement is in methodology, not accuracy: reproducibility, leakage control,
   stratification, cross-validation and fuller evaluation.

4. Small wording fix for the report: the PDF's LogisticRegression in the CV block has no
   random_state, while the script does. Results are identical, since the lbfgs solver is deterministic.
