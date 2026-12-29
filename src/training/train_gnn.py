from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.loader import DataLoader

from src.models.gnn_model import GNNTrajectoryPredictor

DATASET_PATH = Path("data/training_data/highD")
SAVE_PATH = Path("model-repository/gnn/2/gnn_trained.pth")

# Output from Optuna: Best parameters: {'lr': 0.0014164095589482711, 'batch_size': 32, 'hidden_dim': 32} Best epoch: 18
EPOCHS = 18
BATCH_SIZE = 32
LR = 0.001416

# Decides if the Graph layers of the model are active or not
USE_GRAPH = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_data():
    train_data, test_data = [], []

    for file in sorted(DATASET_PATH.glob("*_pyg.pth")):
        
        # Load the .pth file
        graphs = torch.load(file, weights_only=False)
        
        # The number of the scenario used for the split
        number = int(file.name.split("_")[0])
        
        # Splits int train and test data by modulo of the szenario number
        if number % 10 == 9:
            test_data.extend(graphs)
        else:
            train_data.extend(graphs)

    return train_data, test_data


def main():
    train_data, test_data = load_data()
    print(f"Data/Graphs: train {len(train_data)}, test {len(test_data)}")

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE)

    model = GNNTrajectoryPredictor(train_data[0].num_features, hidden_dim=32, use_graph=USE_GRAPH).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.SmoothL1Loss()

    # Create Summary Writer for Tensorboard
    writer = SummaryWriter(f"runs/gnn/{datetime.now():%Y%m%d}_EPOCHS:{EPOCHS}_BATCH_SIZE:{BATCH_SIZE}_LR:{LR}_GRAPH:{USE_GRAPH}")
    
    # --Train and validation loop--
    
    # init best value with infinity (set to first error)
    best_error = float("inf")

    for epoch in range(EPOCHS):
        
        # Set model to train modus (Activates autogradient)
        model.train()

        train_loss = 0.0

        for batch in train_loader:
            batch = batch.to(DEVICE)
            
            # Gradients set to zero
            optimizer.zero_grad()

            # forward pass of model
            pred = model(batch)

            # Calc loss only on batches, where a future of 5 steps exists
            loss = criterion(pred[batch.has_future], batch.y[batch.has_future])

            # backpropagation
            loss.backward()

            # optimize the weights of the model with adam
            optimizer.step()
            
            # Append the current loss
            train_loss += loss.item()
        
        train_loss = train_loss / len(train_loader)

        # --Eval per epoch--

        # Set model to eval mode (Disables autograd)
        model.eval()
        
        # Criterion error
        model_errors = []

        # Baseline error (Constant velocity)
        cv_errors = []

        with torch.no_grad():
            for batch in test_loader:

                batch = batch.to(DEVICE)
                
                # forward pass with test data
                pred = model(batch)
                
                # get ground truth
                y = batch.y[batch.has_future]

                # Error = prediction - ground truth
                model_errors.append(pred[batch.has_future] - y)

                # y = real_pos - CV_pos => cv_error = -y
                cv_errors.append(-y)

        # Root mean squared error of model error
        model_rmse = torch.cat(model_errors).pow(2).mean(dim=0).sqrt()

        # Root mean squared error of baseline
        cv_rmse = torch.cat(cv_errors).pow(2).mean(dim=0).sqrt()
        
        test_loss = model_rmse.mean().item()

        print(f"Epoch {epoch + 1}/{EPOCHS} | Train Loss {train_loss:.4f} | Test Loss {test_loss:.3f} m") 
        
        # Print rmse of model and cv based on long and lateral data
        for second in range(1, 6):
            step = second * 5 - 1
            print(f"  {second}s | long.: model {model_rmse[step, 0]:.2f} m, CV {cv_rmse[step, 0]:.2f} m"
                  f" | lat.: model {model_rmse[step, 1]:.2f} m, CV {cv_rmse[step, 1]:.2f} m")

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/test", test_loss, epoch)
        writer.add_scalar("rmse/val_const_velocity", cv_rmse.mean().item(), epoch)
        
        # Save model with least loss
        if test_loss < best_error:
            best_error = test_loss
            torch.save(model.state_dict(), SAVE_PATH)

    writer.close()


if __name__ == "__main__":
    main()
