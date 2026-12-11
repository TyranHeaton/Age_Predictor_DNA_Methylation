# CS 474 Final Project Plan

## Project question

Can a neural network predict chronological age from whole-blood DNA methylation, and does it perform better than simpler models?

The task is **supervised regression**: methylation measurements are the inputs, and age in years is the number the model learns to predict. The goal is to study an age-related biomarker, not to claim that a model proves a person is aging faster or that an intervention reverses aging.

## Where you are now

- The GSE40279 average-beta matrix and sample-key files are downloaded.
- A Python virtual environment is set up, with GEOparse installed.
- `inspect_geo_metadata.py` successfully reads the metadata for one sample, GSM989827. Its record reports age 67 and sample ID 1001.
- The matrix has 656 sample columns such as `X1001`; the sample key has 656 matching numeric IDs such as `1001`.

## Step-by-step plan

### 1. Start a daily time log

Create a simple log with the date, time spent, and a short description of what you did. Record the work after each session. If you can accurately reconstruct earlier work, record it; do not guess.

The course requires at least 20 hours of model design, building, debugging, experiments, and result analysis. Training runtime while the computer waits does not count. Reading and research are capped at 5 hours, preparation (including data setup and cleaning) at 10 hours, and only the first 30 total hours count toward the hour score.

### 2. Finish the age labels for all samples

You have confirmed how one sample's age appears in GEO metadata. Extend that process to all 656 samples and make a small table with one row per sample. Include the matrix/sample ID, age in years, and GEO accession when available.

Match IDs by value: matrix column `X1001` matches sample-key ID `1001`. Do not match by row order. Check that all 656 IDs are unique and each has exactly one age label. Save the result as a small CSV, for example `data/metadata/sample_ages.csv`.

### 3. Inspect and understand the data

Before modeling, record the matrix's dimensions, age range and distribution, and whether any age labels or methylation values are missing. Make a simple age histogram. Inspect a small slice of the matrix first because the full file is large.

Each CpG site is one potential model input. Its beta value is a number from about 0 to 1 representing methylation at that site. For machine learning, each person will eventually be one row, with CpG values as columns and age as the target.

### 4. Decide how to evaluate models

Set aside a test group before choosing features or tuning models. Keep ages reasonably represented in each split, and save the sample IDs in each split. Use the training data to make modeling choices; use the test data only for the final comparison.

Because there are hundreds of thousands of CpG features but only 656 people, a model that uses every site directly may overfit. Choose a manageable feature-reduction method. Fit that method using training data only, then apply it to validation and test data. Apply the same rule to scaling or normalization.

### 5. Build simple comparisons first

Start with a basic age-prediction baseline, such as predicting the training-set average age for everyone. Then try a standard regression model such as ridge regression. These comparisons help show whether the neural network is learning useful patterns.

Use the same data split and scoring measures for every model. Report RMSE (in years) and MAE (in years); lower values mean smaller prediction errors.

### 6. Build and experiment with a small neural network

Use a small multilayer perceptron (MLP): it takes the selected CpG values as inputs and returns one number, the predicted age. Try a few controlled variations, such as the number of hidden units, learning rate, or regularization. Change one or two choices at a time and record what happened.

Compare training and validation errors to see whether the model is overfitting. Keep notes on experiments, including unsuccessful ones. A neural network that does not beat ridge regression can still produce a useful project if the evaluation is careful and the result is explained.

### 7. Evaluate once on the held-out test data

After choosing the approach using training and validation results, calculate final RMSE and MAE on the held-out test samples. Compare the neural network with the baseline and ridge model. Examine prediction errors across the age range and discuss limitations, including the small sample count and whole-blood-only data.

### 8. Prepare the PDF report

Write 1–2 pages describing the problem, dataset and source, exploratory analysis, model and training choices, data split, experiments, metrics, overfitting checks, and conclusions. Include a useful chart or two. Explain that age prediction from this dataset does not demonstrate lifespan extension or an anti-aging treatment.

Add the daily time log as a separate page of at most one page. Submit one polished PDF with no more than 3 pages total.

### 9. Review the project

Check that the code can be rerun, the split and results are documented, the report's numbers match the saved results, and the time log is complete. Keep the large public data files out of Git commits.

## Example time budget

One possible 30-hour plan is 21 hours of modeling and result analysis, 4 hours of data preparation and exploratory analysis, 2 hours of reading/research, and 3 hours of report writing and final review. Keep reading under 5 hours, preparation under 10 hours, and total credited work at or below 30 hours. Log actual work accurately; use these numbers as planning targets, not entries to copy into the time log.
