from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import random_split
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.loader import DataLoader
from datetime import datetime

from src.models.gnn_model import GNNVehiclePositionPredictor


def main():
    DATASET_PATH = Path("data/training_data/highD")
    SAVE_PATH = Path("model-repository/gnn/1/gnn_trained.pth")

    EPOCHS = 2
    BATCH_SIZE = 16
    HIDDEN_DIM = 64
    LR = 0.001

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    run_name = f"gnn_{datetime.now()}"
    log_dir = Path("runs") / run_name

    writer = SummaryWriter(log_dir=log_dir)

    # Load all scenarios graphs
    graphs = []
    for pth_file in sorted(DATASET_PATH.glob("*.pth")):
        loaded = torch.load(pth_file, weights_only=False)
        graphs.extend(loaded)

    # Train-Test Split: 80%/20%
    val_size = int(len(graphs) * 0.2)
    train_size = len(graphs) - val_size
    train_dataset, val_dataset = random_split(graphs, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = GNNVehiclePositionPredictor(in_features=16, hidden_dim=HIDDEN_DIM).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")

    # Train and Validation loop
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0

        for batch in train_loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()

            pred = model(batch)
            loss = criterion(pred, batch.y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        model.eval()
        val_loss = 0.0
        cv_errors = []
        dt = 0.04

        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(DEVICE)
                pred = model(batch)
                loss = criterion(pred, batch.y)
                val_loss += loss.item()
                
                pos = batch.x[:, :2]
                vel = batch.x[:, 2:4]
                cv_pred = pos + vel * dt
                cv_errors.append(torch.sqrt(((cv_pred - target) ** 2).sum(dime=1)).cpu())

        avg_val_loss = val_loss / len(val_loader)
        const_val_ade = torch.cat(cv_errors).mean().item()

        # Logging loss to tensorboard
        writer.add_scalar("loss_train", avg_train_loss, epoch)
        writer.add_scalar("loss_val", avg_val_loss, epoch)
        writer.add_scalar("val/const_vel_ADE_m", const_val_ade, epoch)
        print(f"Epoch {epoch + 1}/{EPOCHS} | Train: {avg_train_loss:.4f} | Val: {avg_val_loss:.4f} | CV_ADE: {const_val_ade:.4f}")

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), SAVE_PATH)

    writer.close()


if __name__ == "__main__":
    main()
