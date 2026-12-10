# Data Processing

## 1. Overview

This part of the project performs data preprocessing. It contains two scripts:

- `split_mmrbench_datasets`
- `build_all_dataset_splits`

## 2. `split_mmrbench_datasets`

This script separates the downloaded MMR-Bench data according to the individual benchmark datasets. Some datasets included in the original data are not used in the subsequent code.

## 3. `build_all_dataset_splits`

This script splits each individual dataset into training, validation, and test sets according to sample IDs.
