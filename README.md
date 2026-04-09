# Crossover Prediction Pipeline 

A robust, machine learning-based pipeline designed to predict meiotic crossover (CO) events using genomic sequence features, methylation data, and structural annotations.

## Overview
This repository contains the complete analytical workflow used to train predictive models (Random Forest / XGBoost) on genomic windows, infer crossover probabilities on new sequences, and evaluate the results against real biological data.

## Pipeline Structure

1. **`01_train_model.py`**: The high-performance training script. It extracts genomic features (k-mer frequencies, sequence skew, TE density, methylation rates) using parallel processing and trains a Random Forest model. Generates `.joblib` model and scalers.
2. **`02_predict.py`**: The inference engine. Loads a pre-trained model and evaluates unannotated FASTA sequences to predict recombination probabilities across genomic windows. Outputs results to `.tsv`.
3. **`03_visualize.py`**: The evaluation tool. Compares predicted crossover events against a ground-truth `crossovers.bed` dataset, generating comprehensive visualizations (SHAP beeswarm plots, chromosomal distribution, interpolation curves).

## Requirements
* Python 3.8+
* `pandas`, `numpy`, `scikit-learn`, `biopython`
* `joblib`, `matplotlib`, `seaborn`
* *Optional for fast execution:* `pyranges`
* *Optional for evaluation:* `shap`

## Usage
*Note: Due to file size limitations, the raw genomic data (`.fasta`, `.bed`, `.vcf`) and trained models (`.joblib`) are not included in this repository.*

To run the full pipeline locally:
```bash
# 1. Train the model
python 01_train_model.py --recombined data/recombined.fasta --background data/background.fa 

# 2. Generate predictions on new data
python 02_predict.py 

# 3. Visualize results
python 03_visualize.py