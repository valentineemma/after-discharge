# Repository destination: https://github.com/valentineemma/after-discharge
import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _(mo):
    mo.md("""
    # After Discharge | CAI5735 Final Project
    **Emma Valentine · Olivia Barcela**
    
    **Research question:** How well can age, prior-year hospital use, and measures of the current hospital stay predict readmission within 30 days among patients hospitalized with diabetes?
    
    Early readmissions can disrupt recovery. In this retrospective study, we test whether information available by discharge can help identify which encounters had an early return.
    
    [Source: UCI Diabetes 130-US Hospitals, 1999–2008](https://doi.org/10.24432/C5230J)
    """)
    return 


@app.cell
def _():
    # Import the tools needed to load the public data, fit models and evaluate held-out performance.
    import io
    import json
    import zipfile
    from pathlib import Path
    from urllib.request import urlopen
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score
    return (io, json, zipfile, Path, urlopen, plt, np, pd, GroupShuffleSplit, make_pipeline, SimpleImputer, StandardScaler, LogisticRegression, RandomForestClassifier, HistGradientBoostingClassifier, confusion_matrix, roc_curve, roc_auc_score,)


@app.cell
def _(Path, io, pd, urlopen, zipfile):
    # Read the original UCI file. A local copy can be used for offline reproducibility.
    _source = Path(__file__).resolve().with_name("diabetic_data.csv")
    if _source.exists():
        raw = pd.read_csv(_source, na_values="?", low_memory=False)
    else:
        _url = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
        with urlopen(_url, timeout=90) as _response:
            with zipfile.ZipFile(io.BytesIO(_response.read())) as _archive:
                raw = pd.read_csv(_archive.open("diabetic_data.csv"), na_values="?", low_memory=False)
    raw.shape
    return (raw,)


@app.cell
def _(mo, raw):
    # Define predictors available by discharge and retain the patient ID only for splitting.
    features = ["age", "number_inpatient", "number_emergency", "number_outpatient",
                "time_in_hospital", "num_lab_procedures", "num_medications", "number_diagnoses"]
    # Exclude deaths and hospice discharges because follow-up readmission has a different meaning for these encounters.
    cohort = raw.loc[~raw.discharge_disposition_id.isin([11, 13, 14, 19, 20, 21])].copy()
    X = cohort[features].copy()
    # Use decade midpoints to encode the original age bands without implying exact age.
    X["age"] = X["age"].str.extract(r"\[(\d+)-", expand=False).astype(float) + 5
    assert X["age"].notna().all(), "Unexpected age-band format"
    assert cohort.readmitted.isin(["<30", ">30", "NO"]).all()
    y = cohort.readmitted.eq("<30").astype(int)
    groups = cohort.patient_nbr
    mo.md(f"**Cohort:** {len(cohort):,} of {len(raw):,} encounters retained. Positive = recorded readmission in under 30 days (UCI label `<30`). Negative = later or no recorded return. Positives: {y.mean():.1%}.")
    return (features, cohort, X, y, groups,)


@app.cell
def _(GroupShuffleSplit, X, groups, mo, y):
    # Split by patient, so repeat encounters never leak across train, validation and test sets.
    dev, test = next(GroupShuffleSplit(n_splits=1, test_size=.20, random_state=5735).split(X, y, groups))
    _train, _val = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=5736)
                        .split(X.iloc[dev], y.iloc[dev], groups.iloc[dev]))
    train, val = dev[_train], dev[_val]
    assert len(set(groups.iloc[train]) & set(groups.iloc[val])) == 0
    assert len(set(groups.iloc[dev]) & set(groups.iloc[test])) == 0
    mo.md(f"**Patient-grouped split:** {len(train):,} training, {len(val):,} validation and {len(test):,} test encounters (approximately 60/20/20).")
    return (train, val, test,)


@app.cell
def _(HistGradientBoostingClassifier, LogisticRegression, RandomForestClassifier, SimpleImputer, StandardScaler, X, make_pipeline, train, y):
    # Fit a linear baseline, an averaging ensemble and a boosting ensemble on the same training data.
    models = {
        "Logistic regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random forest": make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=120, max_depth=12, min_samples_leaf=20, random_state=5735, n_jobs=2)),
        "Gradient boosting": make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=15, learning_rate=.06, random_state=5735)),
    }
    for _model in models.values():
        _model.fit(X.iloc[train], y.iloc[train])
    return (models,)


@app.cell
def _(X, models, np, pd, roc_auc_score, roc_curve, val, y):
    # Pick the strongest validation AUROC. Tune each threshold by maximizing Youden's J on validation only.
    thresholds, validation_auc = {}, {}
    for _name, _model in models.items():
        _scores = _model.predict_proba(X.iloc[val])[:, 1]
        validation_auc[_name] = roc_auc_score(y.iloc[val], _scores)
        _fpr, _tpr, _cutoffs = roc_curve(y.iloc[val], _scores)
        _eligible = np.flatnonzero(np.isfinite(_cutoffs))
        thresholds[_name] = float(_cutoffs[_eligible[np.argmax((_tpr - _fpr)[_eligible])]])
    best = max(validation_auc, key=validation_auc.get)
    pd.DataFrame({"Validation AUROC": validation_auc, "Validation threshold": thresholds})
    return (thresholds, validation_auc, best,)


@app.cell
def _(X, confusion_matrix, models, pd, roc_auc_score, roc_curve, test, thresholds, y):
    # Freeze the validation thresholds before evaluating test predictions against their observed outcomes.
    results, curves, sweeps = {}, {}, {}
    truth = y.iloc[test]
    for _name, _model in models.items():
        _scores = _model.predict_proba(X.iloc[test])[:, 1]
        _tn, _fp, _fn, _tp = map(int, confusion_matrix(truth, _scores >= thresholds[_name], labels=[0,1]).ravel())
        results[_name] = dict(AUROC=roc_auc_score(truth, _scores), Accuracy=(_tn+_tp)/len(truth),
                              Sensitivity=_tp/(_fn+_tp), Specificity=_tn/(_tn+_fp),
                              TN=_tn, FP=_fp, FN=_fn, TP=_tp)
        _fpr, _tpr, _ = roc_curve(truth, _scores)
        curves[_name] = list(zip(_fpr.tolist(), _tpr.tolist()))
        sweeps[_name] = {f"{_cut:.5f}": confusion_matrix(truth, _scores >= _cut, labels=[0,1]).ravel().tolist()
                          for _cut in [*[_p/100 for _p in range(101)], thresholds[_name]]}
    pd.DataFrame(results).T.round(3)
    return (truth, results, curves, sweeps,)


@app.cell
def _(plt, results):
    # Display a labeled test confusion matrix for every classifier.
    fig_matrix, _axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    for _axis, (_name, _m) in zip(_axes, results.items()):
        _counts = [[_m["TN"], _m["FP"]], [_m["FN"], _m["TP"]]]
        _axis.imshow(_counts, cmap="Blues")
        for _row in range(2):
            for _col in range(2):
                _value = _counts[_row][_col]
                _axis.text(_col, _row, f"{_value:,}", ha="center", va="center",
                           color="white" if _value > max(map(max, _counts))*.6 else "#112233")
        _axis.set(xticks=[0,1], yticks=[0,1], xticklabels=["No", "Yes"],
                  yticklabels=["No", "Yes"], xlabel="Predicted", ylabel="Observed", title=_name)
    fig_matrix
    return 


@app.cell
def _(curves, plt, results):
    # Plot the full test ROC and a chance reference so performance can be compared across thresholds.
    fig_roc, _ax = plt.subplots(figsize=(7, 5), layout="constrained")
    for _name, _points in curves.items():
        _fpr, _tpr = zip(*_points)
        _ax.plot(_fpr, _tpr, label=f"{_name} ({results[_name]['AUROC']:.3f})")
    _ax.plot([0,1], [0,1], "--", color="gray", label="Chance")
    _ax.set(xlabel="False positive rate (1 − specificity)", ylabel="True positive rate (sensitivity)",
            title="ROC curves on the held-out test set", xlim=(0,1), ylim=(0,1))
    _ax.legend(loc="lower right")
    fig_roc
    return 


@app.cell
def _(features, models, pd, thresholds):
    # Score the same invented encounter with each fitted classifier and its validation cutoff.
    profiles = {
        "Routine stay": [65, 0, 0, 1, 3, 32, 12, 5],
        "Repeat admissions": [75, 4, 2, 1, 8, 55, 21, 9],
        "Extended stay": [55, 1, 0, 0, 12, 68, 27, 9],
    }
    demo = pd.DataFrame.from_dict(profiles, orient="index", columns=features)
    example_scores = {name: model.predict_proba(demo)[:,1].tolist() for name, model in models.items()}
    pd.DataFrame([{"Fictional encounter": _p, "Model": _m, "Score": round(_s[_i],4),
                   "Threshold": round(thresholds[_m],4),
                   "Predicted <30 days": "Yes" if _s[_i] >= thresholds[_m] else "No"}
                  for _i, _p in enumerate(demo.index) for _m, _s in example_scores.items()])
    return (profiles, example_scores,)


@app.cell
def _(best, mo, results, thresholds, truth, validation_auc):
    # Interpret model selection and the threshold trade-off without optimizing on the test set.
    _m = results[best]
    mo.md(f"""
    ## Findings
    
    **{best}** was selected because it had the highest validation AUROC ({validation_auc[best]:.3f}).
    On the test set, it achieved AUROC **{_m['AUROC']:.3f}**, accuracy **{_m['Accuracy']:.1%}**,
    sensitivity **{_m['Sensitivity']:.1%}**, and specificity **{_m['Specificity']:.1%}**.
    An always-negative classifier would reach **{1-truth.mean():.1%} accuracy** with zero sensitivity.
    AUROC measures ranking, while sensitivity and specificity describe the decisions at a particular cutoff.
    
    The proposed cutoff is **{thresholds[best]:.5f}**. It maximizes validation sensitivity + specificity − 1,
    giving equal weight to the two class-specific rates. On the test set it missed **{_m['FN']:,}**
    early readmissions and flagged **{_m['FP']:,}** encounters without a recorded early return.
    Those counts show the follow-up workload that comes with detecting more early returns.
    
    The selected discharge features carry some signal, with substantial overlap between the outcome groups.
    These historical records lack modern external validation, follow-up outside the recorded system can be missed,
    and the grouped random split evaluates new patients within the same dataset rather than performance at a future
    hospital. Model scores were not evaluated for calibration. This is an educational retrospective analysis.
    """)
    return 


@app.cell
def _(Path, best, cohort, curves, example_scores, features, json, profiles, raw, results, sweeps, test, thresholds, train, truth, val, validation_auc, y):
    # Export de-identified aggregate results and fictional profiles for the static website when explicitly requested.
    import os as _os
    if _os.environ.get("EXPORT_SITE") == "1":
        # Keep the web chart compact while preserving the full curves above for analysis.
        _plot_curves = {}
        for _name, _points in curves.items():
            _sample = _points[::max(1, (len(_points) + 349) // 350)] + [_points[-1]]
            _plot_curves[_name] = [[round(x, 5), round(y, 5)] for x, y in _sample]
        _data = dict(best=best, cohort=len(cohort), raw=len(raw), prevalence=float(y.mean()),
                     train=len(train), validation=len(val), test=len(test), testPrevalence=float(truth.mean()),
                     features=features, validationAuc=validation_auc, thresholds=thresholds, results=results,
                     curves=_plot_curves, sweeps=sweeps, profiles=profiles, scores=example_scores)
        _destination = Path(__file__).resolve().parent / "docs" / "results.js"
        _destination.write_text("window.study = " + json.dumps(_data, separators=(",", ":")) + ";\n", encoding="utf-8")
    return 


if __name__ == "__main__":
    app.run()
