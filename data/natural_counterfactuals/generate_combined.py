"""
Generate the combined dataset by random sampling without replacement.

Usage:
    python -m data.natural_counterfactuals.generate_combined

The committed combined_dataset.parquet is the one used in the paper. It came from an unseeded
per-dataset sample, so a rerun gives a different file; it is only replaced with --overwrite.
"""
import argparse
import os

import pandas as pd

# settings
datasets = ['attrition', 'breast_cancer_recurrence', 'heart_disease', 'income', 'pima_diabetes', 'bank_marketing', 'moral_machines']
sample = 1000
seed = 42
output_path = 'data/natural_counterfactuals/combined_dataset.parquet'

parser = argparse.ArgumentParser(description="Build the combined dataset")
parser.add_argument("--overwrite", action="store_true", help=f"Replace the existing {output_path}")
args = parser.parse_args()
if os.path.exists(output_path) and not args.overwrite:
    parser.error(f"{output_path} already exists and would be replaced. Pass --overwrite to rebuild it.")

# load datasets
loaded_datasets = {}
for dataset in datasets:
    loaded_datasets.update({dataset:pd.read_parquet(f"data/natural_counterfactuals/{dataset}_counterfactual_dataset_balanced.parquet")})
print("Loaded datasets")

# concat
combined = pd.concat([loaded_datasets[x].sample(sample, random_state=seed).reset_index(drop=True) for x in loaded_datasets.keys()])
print("Sampled and concatenated datasets")

# shuffle and save
combined = combined.sample(len(combined), random_state=seed).reset_index(drop=True) # default is sampling without replacement
combined.to_parquet(output_path)
print(len(combined))
print("Save combined dataset")