# Corrections for readmissionModel_sectioned.ipynb
#
# Each block says which section it belongs to and where to paste it.
# Paste the blocks into the notebook, then run the notebook top to bottom.
# Blocks 7.1 and 7.2 change two existing cells instead of adding a new one.
#
# Contents
#   7.1  XGBoost tuning (grid search on validation)       -> section 7
#   7.2  Use the tuned settings (edit 2 existing cells)   -> section 7
#   7.3  Overfitting check, XGBoost                       -> section 7
#   7.4  Recall-focused threshold                         -> section 7
#   8.1  SHAP dependence plot and waterfall plot            -> section 8
#   9.1  Overfitting check, decision tree                 -> section 9
#   10   NEW: model comparison (table, confusion matrices, ROC curves)
#   11   NEW: cross-validation
#   12   NEW: fairness check (race and gender)
#   Cleanup and report-only notes at the bottom


# =====================================================================
# 7.1  XGBoost tuning
# Section 7. Paste as a new cell right AFTER "Load the prepared data and imports".
# Same idea as the depth search in section 9: try settings, score each one
# on validation with ROC-AUC, keep the best.
# =====================================================================

from sklearn.metrics import roc_auc_score

best_auc_xgb = 0
best_params = None

for depth in [3, 4, 6]:
    for rate in [0.05, 0.1]:
        for trees in [100, 300]:
            model = XGBClassifier(n_estimators=trees, learning_rate=rate, max_depth=depth,
                                  random_state=42, eval_metric="logloss")
            model.fit(X_train, y_train)
            auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
            print(f"depth={depth}, learning_rate={rate}, trees={trees}: validation ROC-AUC = {auc:.4f}")
            if auc > best_auc_xgb:
                best_auc_xgb = auc
                best_params = {"max_depth": depth, "learning_rate": rate, "n_estimators": trees}

print("Best settings:", best_params)
print("Best validation ROC-AUC:", round(best_auc_xgb, 4))


# =====================================================================
# 7.2  Use the tuned settings
# Section 7. Do NOT paste this as a new cell. Change two existing cells:
#
# In "Define the model", replace the XGBClassifier(...) call with:
#
#     xgb_model = XGBClassifier(**best_params, random_state=42, eval_metric="logloss")
#
# In "Train the final model on training + validation", replace it with:
#
#     xgb_model_final = XGBClassifier(**best_params, random_state=42, eval_metric="logloss")
#
# Everything else in section 7 (threshold tuning, test evaluation) stays the same.
# =====================================================================


# =====================================================================
# 7.3  Overfitting check, XGBoost
# Section 7. Paste as a new cell at the END of section 7
# (after "Final test evaluation: ROC-AUC and PR-AUC").
# A big gap between the training score and the validation/test score = overfitting.
# =====================================================================

train_auc_xgb = roc_auc_score(y_train, xgb_model.predict_proba(X_train)[:, 1])
val_auc_xgb = roc_auc_score(y_val, xgb_model.predict_proba(X_val)[:, 1])

train_final_auc_xgb = roc_auc_score(y_train_final, xgb_model_final.predict_proba(X_train_final)[:, 1])
test_auc_xgb = roc_auc_score(y_test, y_scores_test)

print("XGBoost (trained on training set)")
print("  Training ROC-AUC:  ", round(train_auc_xgb, 3))
print("  Validation ROC-AUC:", round(val_auc_xgb, 3))
print("XGBoost final (trained on training + validation)")
print("  Training ROC-AUC:  ", round(train_final_auc_xgb, 3))
print("  Test ROC-AUC:      ", round(test_auc_xgb, 3))
print("Gap (training - test):", round(train_final_auc_xgb - test_auc_xgb, 3))


# =====================================================================
# 7.4  Recall-focused threshold
# Section 7. Paste as a new cell after 7.3.
# The F1 threshold balances precision and recall. In a hospital, missing a
# patient who comes back may matter more, so this finds the highest threshold
# that still catches at least 60% of early readmissions on validation,
# then shows both thresholds on the test set.
# =====================================================================

target_recall = 0.60
recall_threshold = None

for threshold in np.arange(0.50, 0.01, -0.01):
    y_pred_threshold = (y_scores_val >= threshold).astype(int)
    if recall_score(y_val, y_pred_threshold) >= target_recall:
        recall_threshold = round(threshold, 2)
        break

print("Threshold that reaches", target_recall, "recall on validation:", recall_threshold)

for name, threshold in [("F1 threshold", best_threshold), ("Recall threshold", recall_threshold)]:
    y_pred_threshold = (y_scores_test >= threshold).astype(int)
    print(f"\n{name} ({threshold:.2f}) on test:")
    print("  Precision:", round(precision_score(y_test, y_pred_threshold), 3))
    print("  Recall:   ", round(recall_score(y_test, y_pred_threshold), 3))
    print("  Flagged:  ", y_pred_threshold.sum(), "of", len(y_pred_threshold), "stays")


# =====================================================================
# 8.1  SHAP dependence plot and waterfall plot
# Section 8. Paste as a new cell at the END of section 8
# (after "Reload data and rebuild explainer"). Uses shap_values and X_sample from that cell.
# =====================================================================

clean_names = [name.split("__", 1)[1] for name in feature_names]

# Raw (unscaled) test rows, so the plots show real values instead of scaled ones
X_test_raw = X.iloc[test_idx].iloc[:2000]

# Dependence plot: how number_inpatient pushes the prediction up or down
col = clean_names.index("number_inpatient")

plt.figure(figsize=(7, 4))
plt.scatter(X_test_raw["number_inpatient"], shap_values[:, col], alpha=0.3)
plt.xlabel("number_inpatient (3 = 3 or more)")
plt.ylabel("SHAP value (push toward readmission)")
plt.title("SHAP dependence: prior inpatient visits")
plt.axhline(0, color="grey", linestyle="--")
plt.show()

# Waterfall plot: why the model gave one patient a high risk score
# (same information as the lecture's force plot, laid out top to bottom so the labels are readable)
scores_sample = xgb_model_final.predict_proba(X_sample)[:, 1]
i = scores_sample.argmax()

row = X_sample[i].toarray()[0]
row[:len(numerical_features)] = X_test_raw.iloc[i][numerical_features].values   # show real values, not scaled

print("Predicted probability for this stay:", round(scores_sample[i], 3))

explanation = shap.Explanation(
    values=shap_values[i],
    base_values=explainer.expected_value,
    data=row,
    feature_names=clean_names
)
shap.plots.waterfall(explanation, max_display=12)


# =====================================================================
# 9.1  Overfitting check, decision tree
# Section 9. Paste as a new cell at the END of section 9.
# =====================================================================

train_auc_dt = roc_auc_score(y_train, dt_model.predict_proba(X_train)[:, 1])
val_auc_dt = roc_auc_score(y_val, dt_model.predict_proba(X_val)[:, 1])

train_final_auc_dt = roc_auc_score(y_train_final, dt_final.predict_proba(X_train_final)[:, 1])
test_auc_dt = roc_auc_score(y_test, y_scores_test_dt)

print("Decision tree (trained on training set)")
print("  Training ROC-AUC:  ", round(train_auc_dt, 3))
print("  Validation ROC-AUC:", round(val_auc_dt, 3))
print("Decision tree final (trained on training + validation)")
print("  Training ROC-AUC:  ", round(train_final_auc_dt, 3))
print("  Test ROC-AUC:      ", round(test_auc_dt, 3))
print("Gap (training - test):", round(train_final_auc_dt - test_auc_dt, 3))


# =====================================================================
# 10  NEW SECTION: model comparison
# Add a markdown cell "# 10. Model comparison" after section 9, then this cell.
# All numbers are on the test set.
# =====================================================================

from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

y_pred_dt = (y_scores_test_dt >= best_threshold_dt).astype(int)

models = [
    ("Baseline", y_pred_baseline, y_scores_baseline, None),
    ("Decision tree", y_pred_dt, y_scores_test_dt, best_threshold_dt),
    ("XGBoost", y_pred_test, y_scores_test, best_threshold),
]

rows = []
for name, y_pred, y_scores, threshold in models:
    rows.append({
        "model": name,
        "threshold": threshold,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_scores),
        "PR-AUC": average_precision_score(y_test, y_scores),
    })

comparison = pd.DataFrame(rows).set_index("model").round(3)
print(comparison)

# Confusion matrices side by side
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, y_pred, y_scores, threshold) in zip(axes, models):
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, colorbar=False,
                                            display_labels=["Not <30", "<30"])
    ax.set_title(name)
plt.tight_layout()
plt.show()

# ROC curves on one chart
fig, ax = plt.subplots(figsize=(6, 6))
for name, y_pred, y_scores, threshold in models:
    RocCurveDisplay.from_predictions(y_test, y_scores, name=name, ax=ax)
ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
ax.set_title("ROC curves (test set)")
plt.show()


# =====================================================================
# 11  NEW SECTION: cross-validation
# Add a markdown cell "# 11. Cross-validation" after section 10, then this cell.
# Splits the training + validation patients into 5 parts and trains 5 times,
# each time testing on a different part. Same scores every time = stable model.
# The preprocessor is refit inside each round, so nothing leaks from the held-out part.
# Uses the raw (not yet encoded) X_train_val from section 4. Takes a few minutes.
# =====================================================================

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
groups_train_val = groups.iloc[train_val_idx]

cv_models = [
    ("Decision tree", DecisionTreeClassifier(max_depth=best_depth, min_samples_leaf=50, random_state=42)),
    ("XGBoost", XGBClassifier(**best_params, random_state=42, eval_metric="logloss")),
]

for name, model in cv_models:
    pipe = Pipeline([("prep", clone(preprocessor)), ("model", model)])
    scores = cross_val_score(pipe, X_train_val, y_train_val, groups=groups_train_val,
                             cv=cv, scoring="roc_auc")
    print(name)
    print("  ROC-AUC per fold:", scores.round(3))
    print(f"  Mean: {scores.mean():.3f}   Std: {scores.std():.3f}")


# =====================================================================
# 12  NEW SECTION: fairness check
# Add a markdown cell "# 12. Fairness check" after section 11, then this cell.
# Race and gender are not predictors, but we can still check whether the
# final XGBoost model works equally well for each group (test set).
# =====================================================================

test_info = df.iloc[test_idx][["race", "gender"]].copy()
test_info["actual"] = y_test.values
test_info["score"] = y_scores_test
test_info["predicted"] = y_pred_test

for col in ["race", "gender"]:
    rows = []
    for group, part in test_info.groupby(col):
        if len(part) < 100:      # too few stays to say anything
            continue
        rows.append({
            col: group,
            "stays": len(part),
            "actual_<30_%": round(part["actual"].mean() * 100, 1),
            "flagged_%": round(part["predicted"].mean() * 100, 1),
            "recall": round(recall_score(part["actual"], part["predicted"]), 3),
            "precision": round(precision_score(part["actual"], part["predicted"], zero_division=0), 3),
            "ROC-AUC": round(roc_auc_score(part["actual"], part["score"]), 3),
        })
    print(pd.DataFrame(rows).set_index(col), "\n")


# =====================================================================
# Cleanup (no new code)
#   - Section 5: delete "Re-check missing values (repeat of the check in section 2)".
#   - Section 8: keep "Reload data and rebuild explainer" (8.1 uses it), but you can
#     delete the earlier 1000-row SHAP cell, because the reload cell redoes it with 2000 rows.
#   - Repo: remove or rename Copy_of_preProcessing_majClassClassifier.ipynb (old version).
#
# Report only (no code)
#   - Why the threshold was chosen (F1 vs recall, see 7.4 output).
#   - Governance: data is de-identified, results are associations not causes,
#     the model is not validated for clinical use, fairness results from section 12.
# =====================================================================
