import optuna
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

from src.models.gnn_model import GNNTrajectoryPredictor
from src.training.train_gnn import DEVICE, load_data

EPOCHS = 20

def objective(trial):
    
    # Sugest start values for test
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])
    hidden_dim = trial.suggest_categorical("hidden_dim", [32, 64, 128])
    
    # Normal train definitions
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=batch_size)
    model = GNNTrajectoryPredictor(train_data[0].num_features, hidden_dim=hidden_dim).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.SmoothL1Loss()
    test_losses = []
    
    # train loop
    for epoch in range(EPOCHS):
        model.train()
        for batch in train_loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(batch)[batch.has_future], batch.y[batch.has_future])
            loss.backward()
            optimizer.step()

        model.eval()
        test_loss = 0.0
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(DEVICE)
                test_loss += criterion(model(batch)[batch.has_future], batch.y[batch.has_future]).item()
        test_losses.append(test_loss / len(test_loader))

    trial.set_user_attr("best_epoch", test_losses.index(min(test_losses)) + 1)
    return min(test_losses)

if __name__ == "__main__":
    
    train_data, test_data = load_data()
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=20)

    print("Best parameters:", study.best_params)
    print("Best epoch:", study.best_trial.user_attrs["best_epoch"])
