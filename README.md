# After Discharge
CAI5735 final project by **Emma Valentine and Olivia Barcela**.

**Research question:** How well can age, prior-year hospital use, and measures of the current hospital stay predict readmission within 30 days among patients hospitalized with diabetes?

- [Interactive app](https://valentineemma.github.io/after-discharge/)
- [Marimo analysis source](analysis.py)
- Video walkthrough: link pending recording and upload.

## Run the notebook

1. Clone or download the repository and open a terminal in the project folder.
2. Use Python 3.11 or newer and run `python -m pip install -r requirements.txt`.
3. Run `python -m marimo edit analysis.py`. The notebook downloads the official UCI ZIP when no local CSV is present. For offline use, extract `diabetic_data.csv` from the [UCI download](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008) next to `analysis.py`.

The web app lives in `docs/`. Open `docs/index.html` to preview locally. To regenerate its aggregate data in PowerShell, set `$env:EXPORT_SITE='1'` and run `python -m marimo export html analysis.py -o notebook.html --force`. On macOS/Linux prefix the same command with `EXPORT_SITE=1`.

## Source

Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). [Diabetes 130-US Hospitals for Years 1999–2008](https://doi.org/10.24432/C5230J). UCI Machine Learning Repository. CC BY 4.0.


## Evaluation

Gradient boosting led on validation AUROC (0.635) and reached 0.641 AUROC on 19,858 held-out encounters. The validation cutoff of 0.12285 yielded 49.9% sensitivity and 69.3% specificity on the test set. The app lets readers explore that trade-off.
