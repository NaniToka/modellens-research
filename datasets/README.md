# ModelLens Benchmark Datasets

This directory manages dataset specifications, schemas, data cards, and synthetic sample data.

## Structure
- `schemas/`: JSON schemas validating feature definitions, data types, and target distributions.
- `data_cards/`: Standardized documentation for research provenance, collection, and ethical use.
- `sample_data/`: Deterministic synthetic benchmarks for unit testing and CI reproduction.

## Benchmark Suites
1. **Shortcut Synthetic**: Tunable correlation generator with stable, spurious, and nuisance features.
2. **Credit Card Fraud**: Highly imbalanced financial anomaly detection.
3. **Credit Risk**: Multi-feature tabular risk assessment with demographic attributes.
4. **Student Performance**: Tabular social and academic indicators.
