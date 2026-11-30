"""Generic CSV tabular dataset loader with schema inference and stratified partitioning."""
import csv
from pathlib import Path
from typing import Optional, List
from .base import BaseDataset, DatasetSplits, DatasetMetadata
from ..preprocessing.splits import stratified_split


class CSVTabularDataset(BaseDataset):
    """Loads any numeric CSV file into leakage-safe 4-way stratified DatasetSplits."""

    def __init__(self, csv_path: str, target_column: str = "target", name: Optional[str] = None, random_seed: int = 42):
        super().__init__(random_seed)
        self.csv_path = Path(csv_path)
        self.target_column = target_column
        self.name = name or self.csv_path.stem

    def load(self) -> DatasetSplits:
        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV dataset not found: {self.csv_path}")

        with open(self.csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames or []
            if self.target_column not in headers:
                raise ValueError(f"Target column '{self.target_column}' not in CSV headers: {headers}")
            feature_names = [h for h in headers if h != self.target_column]

            X: List[List[float]] = []
            y: List[int] = []
            for row in reader:
                X.append([float(row[col]) for col in feature_names])
                y.append(int(float(row[self.target_column])))

        X_tr, y_tr, X_va, y_va, X_ca, y_ca, X_te, y_te = stratified_split(
            X, y, random_seed=self.random_seed
        )
        return DatasetSplits(
            X_train=X_tr, y_train=y_tr, X_val=X_va, y_val=y_va,
            X_calib=X_ca, y_calib=y_ca, X_test=X_te, y_test=y_te,
            feature_names=feature_names,
            metadata=DatasetMetadata(self.name, f"CSV dataset loaded from {self.csv_path.name}", len(feature_names)),
        )
