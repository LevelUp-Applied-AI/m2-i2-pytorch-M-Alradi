import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import itertools
import time
import matplotlib.pyplot as plt
from utils import save_json, save_plot

class HousingModel(nn.Module):

    def __init__(self, hidden_size):
        super().__init__()
        self.layer1 = nn.Linear(5, hidden_size)
        self.relu1  = nn.ReLU()
        self.layer2 = nn.Linear(hidden_size, hidden_size)
        self.relu2  = nn.ReLU()
        self.layer3 = nn.Linear(hidden_size, 1)
    
    def forward(self, x):
        output = self.layer1(x)
        output = self.relu1(output)
        output = self.layer2(output)
        output = self.relu2(output)
        output = self.layer3(output)
        return output
    

def load_data():
    df = pd.read_csv("data/housing.csv")

    feature_cols = ['area_sqm', 'bedrooms', 'floor', 
                    'age_years', 'distance_to_center_km']

    X = df[feature_cols]
    y = df[['price_jod']]

    # Standardize features
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    
    # Normalize target
    y_mean, y_std = y.mean().item(), y.std().item() 
    y_norm = (y - y_mean) / y_std
    
    # Convert to tensors
    X_tensor = torch.tensor(X.values, dtype=torch.float32)
    y_tensor = torch.tensor(y_norm.values, dtype=torch.float32)

    # Fixed seed for SAME split every experiment
    torch.manual_seed(42)
    indices = torch.randperm(len(X_tensor))

    X_tensor = X_tensor[indices]
    y_tensor = y_tensor[indices]
    
    split = int(0.8 * len(X_tensor))
    return X_tensor[:split], X_tensor[split:], y_tensor[:split], y_tensor[split:], y_mean, y_std



def run_experiment(lr, hidden_size, num_epochs):
    X_train, X_test, y_train, y_test, y_mean, y_std = load_data()

    model = HousingModel(hidden_size)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    start = time.time()
    for _ in range(num_epochs):
        optimizer.zero_grad()
        preds = model(X_train)
        loss = criterion(preds, y_train)
        loss.backward()
        optimizer.step()
    training_time = time.time() - start

    # Evaluate
    with torch.no_grad():
        test_preds = model(X_test)
    train_loss = loss.item()
    test_loss = criterion(test_preds, y_test).item()

    # Rescale predictions back to original prices
    test_preds_rescaled = test_preds.numpy().flatten() * y_std + y_mean
    test_actual = y_test.numpy().flatten() * y_std + y_mean

    mae = np.mean(np.abs(test_actual - test_preds_rescaled))
    ss_res = np.sum((test_actual - test_preds_rescaled) ** 2)
    ss_tot = np.sum((test_actual - np.mean(test_actual)) ** 2)
    r2 = 1 - (ss_res / ss_tot)

    return {
        "learning_rate": float(lr),
        "hidden_size": int(hidden_size),
        "epochs": int(num_epochs),
        "train_loss": float(train_loss),
        "test_loss": float(test_loss),
        "test_mae": float(mae),
        "test_r2": float(r2),
        "training_time": float(training_time)
    }


# Hyperparameter grid
learning_rates = [0.001, 0.005, 0.01]
hidden_sizes = [128, 256]
epochs_list = [500, 1000]

grid = list(itertools.product(learning_rates, hidden_sizes, epochs_list))

def print_leaderboard(results):

    sorted_results = sorted(results, key=lambda x: x["test_mae"])

    print("\nTop 10 Configurations:")
    print("Rank | LR | Hidden | Epochs | Test MAE | Test R² | Time (s)")
    print("-" * 70)

    for i, r in enumerate(sorted_results[:10]):
        print(f"{i+1:4d} | "
              f"{r['learning_rate']:6} | "
              f"{r['hidden_size']:6} | "
              f"{r['epochs']:6} | "
              f"{r['test_mae']:10.2f} | "
              f"{r['test_r2']:8.4f} | "
              f"{r['training_time']:8.2f}")
        

def create_plot(results):
    df = pd.DataFrame(results)
    markers_list = ['o', 's', '^', 'v', 'D', '*']
    
    marker_cycle = itertools.cycle(markers_list)
    epoch_marker = {epoch: next(marker_cycle) for epoch in df['epochs'].unique()}

    for hidden in df['hidden_size'].unique():
        for epoch in df['epochs'].unique():
            subset = df[(df['hidden_size']==hidden) & (df['epochs']==epoch)]
            plt.scatter(subset['learning_rate'], subset['test_mae'],
                        label=f"Hidden {hidden}, Epoch {epoch}",
                        marker=epoch_marker[epoch])

    plt.xscale("log")
    plt.xlabel("Learning Rate")
    plt.ylabel("Test MAE (JOD)")
    plt.title("MAE vs Learning Rate")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)

    # Save using Utils function
    save_plot(plt.gcf(), "experiment_summary.png")


def main():
    results = []
    print(f"Running {len(grid)} experiments...\n")
    for i, (lr, hidden, epochs) in enumerate(grid):
        print(f"[{i+1}/{len(grid)}] LR={lr}, Hidden={hidden}, Epochs={epochs}")
        result = run_experiment(lr, hidden, epochs)
        results.append(result)
        if result["test_mae"] < 10000:
            print(f"Target achieved! Test MAE {result['test_mae']:.2f} JOD")

    # Save results
    save_json(results, "experiments.json")

    # Save best configuration
    best_result = min(results, key=lambda r: r["test_mae"])
    save_json(best_result, "best_experiment.json")
    print_leaderboard(results)
    create_plot(results)

if __name__ == "__main__":
    main()