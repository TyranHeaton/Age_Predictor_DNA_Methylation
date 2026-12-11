# CS 474 Final Project

## Project question

Can a neural network predict chronological age from whole-blood DNA methylation, and does it perform better than simpler models?

This project will compare a neural-network model with simpler baselines. The goal is to study age prediction from methylation data, not to claim that the model measures or reverses biological aging.

## Dataset

The project uses **GSE40279**, a public DNA methylation study of whole-blood samples from 656 people. The study measured more than 450,000 CpG sites per sample.

- [GSE40279 on NCBI GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279)
- [Original study](https://pmc.ncbi.nlm.nih.gov/articles/PMC3780611/)

Use the processed average-beta methylation values and the sample age information. The files ending in `.txt.gz` are compressed; Python can read them without manually uncompressing them.

## Downloading the data

On the GEO record, find **Supplementary files** and download:

- `GSE40279_average_beta.txt.gz` for the complete processed matrix; **or** all four `GSE40279_average_beta_GSM...txt.gz` files, which split the matrix into sample groups. Do not download both versions.
- `GSE40279_sample_key.txt.gz` for sample cross-referencing.

The full matrix is large. To check that the file format works before downloading everything, start with one of the four smaller average-beta files and the sample key.

## Local data files

Store downloaded files under `data/raw/`. These data files are large, so keep them out of Git commits. Add this line to the repository's `.gitignore`:

```gitignore
data/
```

Do not download the raw signal-intensity files for the initial analysis; the processed average-beta values are the intended starting point.
