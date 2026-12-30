# Predicting Age from DNA Methylation

A PyTorch neural network that predicts a person's age from DNA methylation measured in their blood.

## Result

| Model | Mean absolute error |
|---|---|
| Neural network (best run) | 9.9 years |
| Baseline (always guess the average training age) | about 12 years |

The network beat the baseline by roughly 17%, so it learned a real signal, but it is not a highly accurate age predictor. Results vary between runs because no random seed is set for the network.

## Data

[GSE40279](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279) is a public study of whole-blood samples from 656 people, with more than 450,000 CpG sites measured per person ([original study](https://pmc.ncbi.nlm.nih.gov/articles/PMC3780611/)). Each value runs from 0 (little methylation at that site) to 1 (a lot).

## Approach

1. Read each person's age from the study metadata and match it to the right column of the methylation data.
2. Split the people into training, validation and test sets.
3. Reduce 450,000+ features to 50 with PCA. PCA is fit on the training data only, so no information leaks from the validation or test sets.
4. Train a small network (50 inputs, hidden layers of 8 and 4, one output) with Adam and mean squared error.
5. Compare its error with the average-age baseline.

## Limitations and future work

- The only comparison is an average-age baseline. A simpler model, such as elastic net regression, would be a stronger one.
- Training is short (100 updates). Training longer, with early stopping based on validation error, may improve accuracy.
- The reported result is the best run. Setting random seeds and averaging several runs would give a more reliable estimate.

## Running it

1. Install the packages:

   ```
   pip install GEOparse pandas numpy torch scikit-learn
   ```

2. Download `GSE40279_average_beta.txt.gz` from the Supplementary files section of the [GEO page](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279) and put it in the main project folder. The file is large.

3. Run:

   ```
   python project.py
   ```

The script prints the validation error for the network and for the baseline.
