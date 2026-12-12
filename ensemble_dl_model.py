"""
ensemble_dl_model.py
Ensemble Model B: Combines 4 Deep Learning architectures (PyTorch) into a
unified ensemble for Strava / IoT Human Activity Recognition (HAR) telemetry,
with proper preprocessing (median imputation + RobustScaler + finite clamping)
and built-in dataset loading for 'public' or 'private' datasets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, RobustScaler
from torch.utils.data import DataLoader, TensorDataset

from ensemble_ml_model import FEATURE_COLUMNS, load_strava_dataset


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class ResidualTabularNet(nn.Module):
    def __init__(self, in_features: int, num_classes: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_features, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.res1 = ResidualBlock(hidden_dim, dropout=0.15)
        self.res2 = ResidualBlock(hidden_dim, dropout=0.15)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.res2(self.res1(self.in_proj(x))))


class Conv1DActivityNet(nn.Module):
    def __init__(self, in_features: int, num_classes: int, channels: int = 32) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(in_channels=channels, out_channels=channels * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels * 2),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(channels * 2 + in_features, 64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = torch.mean(self.conv(x.unsqueeze(1)), dim=-1)
        return self.head(torch.cat([pooled, x], dim=-1))


class RecurrentActivityNet(nn.Module):
    def __init__(self, in_features: int, num_classes: int, hidden_size: int = 48) -> None:
        super().__init__()
        self.gru = nn.GRU(input_size=1, hidden_size=hidden_size, num_layers=1, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(hidden_size * 2, 48), nn.ReLU(), nn.Dropout(0.15), nn.Linear(48, num_classes))
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x.unsqueeze(-1))
        return self.head(out[:, -1, :])


class AttentionActivityNet(nn.Module):
    def __init__(self, in_features: int, num_classes: int, d_model: int = 32, nhead: int = 4) -> None:
        super().__init__()
        self.token_proj = nn.Linear(1, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, max(1, in_features), d_model) * 0.02)
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, 48), nn.SiLU(), nn.Dropout(0.15), nn.Linear(48, num_classes))
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.token_proj(x.unsqueeze(-1)) + self.pos_emb[:, : x.size(1), :]
        attn_out, _ = self.attn(tokens, tokens, tokens)
        return self.head(self.norm(tokens + attn_out).mean(dim=1))


@dataclass
class DLActivityEnsemble:
    """Ensemble Model B combining ResNet-MLP, 1D-CNN, BiGRU, and Multi-Head Attention."""

    epochs: int = 60
    batch_size: int = 16
    lr: float = 1e-3
    random_state: int = 42

    def __post_init__(self) -> None:
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = RobustScaler()
        self.label_encoder = LabelEncoder()
        self.classes_: np.ndarray = np.array([])
        self.models: Dict[str, nn.Module] = {}
        self.model_weights: Dict[str, float] = {
            "resnet_mlp": 0.25,
            "conv1d_net": 0.25,
            "gru_net": 0.25,
            "attention_net": 0.25,
        }

    def load_dataset(self, dataset_choice: str = "public", custom_folder: Optional[str] = None, deduplicate: bool = False) -> Tuple[pd.DataFrame, Dict]:
        return load_strava_dataset(dataset_choice=dataset_choice, custom_folder=custom_folder, deduplicate=deduplicate)

    def _transform_X(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        cols = [c for c in FEATURE_COLUMNS if c in df.columns]
        X_raw = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        X_raw = np.where(np.isfinite(X_raw), X_raw, np.nan)
        X_imp = self.imputer.fit_transform(X_raw) if fit else self.imputer.transform(X_raw)
        X_sc = self.scaler.fit_transform(X_imp) if fit else self.scaler.transform(X_imp)
        X_clean = np.clip(np.nan_to_num(X_sc, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
        return X_clean.astype(np.float32)

    def _init_architectures(self, n_features: int, num_classes: int) -> Dict[str, nn.Module]:
        torch.manual_seed(self.random_state)
        return {
            "resnet_mlp": ResidualTabularNet(n_features, num_classes).to(self.device),
            "conv1d_net": Conv1DActivityNet(n_features, num_classes).to(self.device),
            "gru_net": RecurrentActivityNet(n_features, num_classes).to(self.device),
            "attention_net": AttentionActivityNet(n_features, num_classes).to(self.device),
        }

    def fit(self, df: pd.DataFrame, y_labels: pd.Series) -> "DLActivityEnsemble":
        X_np = self._transform_X(df, fit=True)
        y_enc = self.label_encoder.fit_transform(y_labels.astype(str))
        self.classes_ = self.label_encoder.classes_
        self.models = self._init_architectures(X_np.shape[1], len(self.classes_))

        loader = DataLoader(
            TensorDataset(torch.tensor(X_np, dtype=torch.float32), torch.tensor(y_enc, dtype=torch.long)),
            batch_size=min(self.batch_size, max(1, len(X_np))),
            shuffle=True,
        )
        criterion = nn.CrossEntropyLoss()
        for net in self.models.values():
            optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
            net.train()
            for _ in range(self.epochs):
                for bx, by in loader:
                    bx, by = bx.to(self.device), by.to(self.device)
                    optimizer.zero_grad()
                    loss = criterion(net(bx), by)
                    loss.backward()
                    optimizer.step()
        return self

    def fit_from_dataset(
        self,
        dataset_choice: str = "public",
        target_col: str = "raw_activity_type",
        custom_folder: Optional[str] = None,
        deduplicate: bool = False,
    ) -> Tuple["DLActivityEnsemble", pd.DataFrame, Dict]:
        df, meta = self.load_dataset(dataset_choice=dataset_choice, custom_folder=custom_folder, deduplicate=deduplicate)
        self.fit(df, df[target_col])
        return self, df, meta

    def predict_proba_per_model(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        bx = torch.tensor(self._transform_X(df, fit=False), dtype=torch.float32, device=self.device)
        out: Dict[str, np.ndarray] = {}
        for name, net in self.models.items():
            net.eval()
            with torch.no_grad():
                out[name] = torch.softmax(net(bx), dim=-1).cpu().numpy()
        return out

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        per_model = self.predict_proba_per_model(df)
        total_w = sum(self.model_weights.values())
        agg = np.zeros((len(df), len(self.classes_)), dtype=np.float64)
        for name, probs in per_model.items():
            agg += (self.model_weights.get(name, 1.0) / total_w) * probs
        return agg

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.label_encoder.inverse_transform(np.argmax(self.predict_proba(df), axis=1))

    def predict_from_dataset(
        self,
        dataset_choice: str = "private",
        custom_folder: Optional[str] = None,
        deduplicate: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, Dict]:
        df, meta = self.load_dataset(dataset_choice=dataset_choice, custom_folder=custom_folder, deduplicate=deduplicate)
        proba = self.predict_proba(df)
        preds = self.label_encoder.inverse_transform(np.argmax(proba, axis=1))
        return preds, proba, df, meta