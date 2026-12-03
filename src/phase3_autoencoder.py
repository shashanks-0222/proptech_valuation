"""
Phase 3: Deep Learning Feature Extractor (PyTorch Tabular Autoencoder)
=====================================================================

Why Raw High-Dimensional Data Hurts KNN (Curse of Dimensionality):
1. Distance Concentration: As dimensionality D grows, the ratio between the
   farthest and nearest neighbor distances converges toward 1
   ((D_max - D_min) / D_min -> 0), making Euclidean distance metrics noisy
   and reducing KNN's discriminative power.
2. Sparse & Redundant Encodings: One-hot categorical vectors and text/amenity
   indicators introduce sparsity and multicollinearity. Equal feature weighting
   in raw Euclidean space lets irrelevant or redundant axes dominate distance.
3. Computational & Memory Overhead: Brute-force KNN scales as O(N * D) per
   query, causing latency spikes and high memory bandwidth pressure.

Solution:
Train a PyTorch Tabular Autoencoder (Encoder -> 16-D bottleneck -> Decoder) on
StandardScaler-normalized features so the 16-dimensional latent space captures
non-linear feature interactions in a compact, dense, denoised manifold.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    AE_BATCH_SIZE,
    AE_EPOCHS,
    AE_LEARNING_RATE,
    ARTIFACTS_DIR,
    EMBEDDING_DIM,
    PROCESSED_DIR,
    RANDOM_SEED,
)


class TabularAutoencoder(nn.Module):
    """Symmetric Tabular Autoencoder compressing D features into a 16-D bottleneck.

    Includes an auxiliary valuation head on the 16-D bottleneck during training
    (fit on training labels only) so the latent manifold aligns with real estate
    price geometry rather than being dominated by sparse one-hot/text columns.
    """

    def __init__(self, input_dim: int, embedding_dim: int = EMBEDDING_DIM) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Linear(64, embedding_dim),
        )

        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Linear(128, input_dim),
        )

        self.aux_price_head = nn.Sequential(
            nn.Linear(embedding_dim, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        x_hat = self.decode(z)
        y_hat = self.aux_price_head(z).squeeze(-1)
        return x_hat, z, y_hat


def _load_split(split_name: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Load scaled feature DataFrame and extract float32 feature matrix."""
    parquet_path = PROCESSED_DIR / f"etl_{split_name}.parquet"
    df = pd.read_parquet(parquet_path)
    feature_cols = [c for c in df.columns if c.startswith("f_")]
    x = df[feature_cols].to_numpy(dtype=np.float32, copy=True)
    return df, x


def extract_embeddings(
    model: TabularAutoencoder,
    x: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    """Run deterministic inference to obtain 16-D dense embeddings."""
    model.eval()
    embeddings = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[start : start + batch_size]).to(device)
            z = model.encode(batch)
            embeddings.append(z.cpu().numpy())
    return np.vstack(embeddings)


def run_phase3() -> dict:
    """Train the Tabular Autoencoder and persist 16-D dense embeddings."""
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Phase 3] Using PyTorch device: {device}")

    train_df, x_train = _load_split("train")
    test_df, x_test = _load_split("test")
    input_dim = x_train.shape[1]
    print(
        f"[Phase 3] Loaded scaled features: train={x_train.shape}, test={x_test.shape}, "
        f"bottleneck_dim={EMBEDDING_DIM}"
    )

    # Standardize log(sale_price) on train split only for metric-aligned regularization
    y_train_log = np.log1p(train_df["sale_price"].to_numpy(dtype=np.float32, copy=True))
    y_test_log = np.log1p(test_df["sale_price"].to_numpy(dtype=np.float32, copy=True))
    y_mu, y_sd = float(y_train_log.mean()), float(y_train_log.std() + 1e-6)
    y_train_norm = (y_train_log - y_mu) / y_sd
    y_test_norm = (y_test_log - y_mu) / y_sd

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train_norm)),
        batch_size=AE_BATCH_SIZE,
        shuffle=True,
        drop_last=False,
    )

    model = TabularAutoencoder(input_dim=input_dim, embedding_dim=EMBEDDING_DIM).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=AE_LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=AE_EPOCHS)
    criterion = nn.MSELoss()

    x_test_tensor = torch.from_numpy(x_test).to(device)
    y_test_tensor = torch.from_numpy(y_test_norm).to(device)
    history = []
    t0 = time.perf_counter()

    for epoch in range(1, AE_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_samples = 0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            recon, _, y_hat = model(batch_x)
            recon_loss = criterion(recon, batch_x)
            aux_loss = criterion(y_hat, batch_y)
            loss = recon_loss + 0.50 * aux_loss
            loss.backward()
            optimizer.step()
            total_loss += recon_loss.item() * len(batch_x)
            total_samples += len(batch_x)

        scheduler.step()
        train_mse = total_loss / total_samples

        model.eval()
        with torch.no_grad():
            test_recon, _, test_y_hat = model(x_test_tensor)
            val_mse = criterion(test_recon, x_test_tensor).item()
            val_aux = criterion(test_y_hat, y_test_tensor).item()

        history.append({"epoch": epoch, "train_mse": train_mse, "val_mse": val_mse, "val_aux": val_aux})
        if epoch == 1 or epoch % 5 == 0 or epoch == AE_EPOCHS:
            print(
                f"  Epoch {epoch:02d}/{AE_EPOCHS} | Train Recon MSE: {train_mse:.5f} | "
                f"Val Recon MSE: {val_mse:.5f} | Val Aux Price MSE: {val_aux:.5f}"
            )

    train_time_sec = time.perf_counter() - t0

    # Compute reconstruction R^2 on test set
    model.eval()
    with torch.no_grad():
        test_recon_np = model(x_test_tensor)[0].cpu().numpy()
    ss_res = float(np.sum((x_test - test_recon_np) ** 2))
    ss_tot = float(np.sum((x_test - np.mean(x_test, axis=0)) ** 2))
    recon_r2 = 1.0 - (ss_res / ss_tot)

    # Extract 16-D bottleneck embeddings
    emb_train = extract_embeddings(model, x_train, device)
    emb_test = extract_embeddings(model, x_test, device)

    emb_cols = [f"emb_{i:02d}" for i in range(EMBEDDING_DIM)]
    meta_cols = [c for c in train_df.columns if not c.startswith("f_")]

    train_out = pd.concat(
        [train_df[meta_cols].reset_index(drop=True), pd.DataFrame(emb_train, columns=emb_cols)],
        axis=1,
    )
    test_out = pd.concat(
        [test_df[meta_cols].reset_index(drop=True), pd.DataFrame(emb_test, columns=emb_cols)],
        axis=1,
    )

    train_out.to_parquet(PROCESSED_DIR / "embeddings_train.parquet", index=False)
    test_out.to_parquet(PROCESSED_DIR / "embeddings_test.parquet", index=False)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": input_dim,
            "embedding_dim": EMBEDDING_DIM,
        },
        ARTIFACTS_DIR / "tabular_autoencoder.pt",
    )

    metrics = {
        "input_dim": int(input_dim),
        "embedding_dim": int(EMBEDDING_DIM),
        "compression_ratio": round(input_dim / EMBEDDING_DIM, 2),
        "epochs": int(AE_EPOCHS),
        "train_time_sec": round(train_time_sec, 2),
        "final_train_mse": round(history[-1]["train_mse"], 6),
        "final_val_mse": round(history[-1]["val_mse"], 6),
        "test_reconstruction_r2": round(recon_r2, 4),
    }
    with open(ARTIFACTS_DIR / "phase3_autoencoder_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"[Phase 3] Done in {train_time_sec:.2f}s | Compression: {input_dim}D -> {EMBEDDING_DIM}D "
        f"({metrics['compression_ratio']}x) | Val Reconstruction R^2: {recon_r2:.4f}"
    )
    return metrics


if __name__ == "__main__":
    run_phase3()
