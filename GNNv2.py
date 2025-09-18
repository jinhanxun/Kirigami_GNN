import os
import json
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool
from sklearn.model_selection import train_test_split
import networkx as nx
import random
from scipy.interpolate import interp1d
import re
# -----------------------------
# 1️⃣ Load Force Data from Preprocessed JSON (with Interpolation)
# -----------------------------
def load_force_data_interp_json(json_path):
    with open(json_path, "r") as f:
        data = json.load(f)

    force_x = np.array(data["force_x"]).flatten()
    force_y = np.array(data["force_y"]).flatten()
    disp_x = np.array(data["disp_x"]).flatten()
    disp_y = np.array(data["disp_y"]).flatten()

    if len(force_x) < 2 or len(force_y) < 2:
        return None, None

    # Interpolate/extrapolate to 20 points
    new_disp_x = np.linspace(np.min(disp_x), np.max(disp_x), 30)
    new_disp_y = np.linspace(np.min(disp_y), np.max(disp_y), 30)


    interp_fx = interp1d(disp_x, force_x, kind='linear', fill_value='extrapolate')
    interp_fy = interp1d(disp_y, force_y, kind='linear', fill_value='extrapolate')



    force_x_interp = interp_fx(new_disp_x)
    force_y_interp = interp_fy(new_disp_y)

    combined_force = np.concatenate([force_x_interp, force_y_interp])  # shape: (60,)
    norm_factor = np.max(np.abs(combined_force))
    normed_force = combined_force / norm_factor if norm_factor != 0 else combined_force

    return torch.tensor(normed_force, dtype=torch.float), norm_factor

# -----------------------------
# 2️⃣ Data Augmentation: Rotate 90° and Swap Force Axes
# -----------------------------
def augment_graph_and_force(graph_path, force_path):
    with open(graph_path, 'r') as f:
        graph_data = json.load(f)

    node_features = []
    node_id_map = {}
    for i, node in enumerate(graph_data["nodes"]):
        x, y = node["x"], node["y"]
        node_features.append([-y, x])  # 90° CCW rotation
        node_id_map[node["id"]] = i

    edge_index = []
    for edge in graph_data["edges"]:
        source = node_id_map[edge["source"]]
        target = node_id_map[edge["target"]]
        edge_index.append([source, target])

    x = torch.tensor(node_features, dtype=torch.float)
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()

    y, norm_factor = load_force_data_interp_json(force_path)
    if y is None:
        y = torch.zeros(60, dtype=torch.float)
        norm_factor = 1.0
    else:
        y = torch.cat([y[30:], y[:30]])  # Swap x/y components

    data = Data(x=x, edge_index=edge_index, y=y)
    data.norm_factor = norm_factor
    return data

# -----------------------------
# 3️⃣ Define Dataset
# -----------------------------
class KirigamiGNN(torch.nn.Module):
    def __init__(self, in_channels=2, hidden_channels=128, out_channels=60):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GATConv(hidden_channels, hidden_channels, heads=4, concat=False)
        self.conv3 = GCNConv(hidden_channels, hidden_channels)
        self.pool = global_mean_pool
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(hidden_channels, 84),
            torch.nn.ReLU(),
            torch.nn.Linear(84, out_channels)
        )

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        x = self.pool(x, data.batch)
        return self.mlp(x)
    
def visualize_microstructure_and_force(model, train_loader, test_loader, epoch, save_dir="figures_GNN_random"):
    model.eval()
    device = next(model.parameters()).device

    # Prepare epoch-specific folder
    epoch_dir = os.path.join(save_dir, f"epoch_{epoch:04d}")
    os.makedirs(epoch_dir, exist_ok=True)

    # Collect samples
    train_batches = list(iter(train_loader))
    test_batches = list(iter(test_loader))
    random.shuffle(train_batches)
    random.shuffle(test_batches)

    all_batches = [
        ("Train", train_batches[:12]),
        ("Test", test_batches[:12])
    ]

    sample_id = 1
    for label, batches in all_batches:
        for batch in batches:
            batch = batch.to(device)
            with torch.no_grad():
                pred = model(batch).cpu().numpy()
            true = batch.y.view(-1, 60).cpu().numpy()
            norm_factor = batch.norm_factor[0].item() if hasattr(batch, "norm_factor") else 1.0

            pred_sample = pred[0] * norm_factor
            true_sample = true[0] * norm_factor

            fig, axes = plt.subplots(1, 2, figsize=(12, 6))

            # ➤ Microstructure (only graph 0 in batch)
            G = nx.Graph()
            node_mask = batch.batch == 0
            node_indices = node_mask.nonzero(as_tuple=False).view(-1)
            node_pos = {i.item(): tuple(batch.x[i].cpu().numpy()) for i in node_indices}
            G.add_nodes_from(node_pos)

            edges = batch.edge_index.t().cpu().numpy()
            valid = set(node_pos.keys())
            filtered_edges = [(a, b) for a, b in edges if a in valid and b in valid]
            G.add_edges_from(filtered_edges)

            nx.draw(G, pos=node_pos, ax=axes[0], node_size=2, edge_color="gray", width=0.2)
            axes[0].set_title(f"{label} Microstructure - Sample {sample_id}")
            axes[0].set_aspect('equal')

            # ➤ Force Prediction
            steps = np.arange(30)
            axes[1].plot(steps, true_sample[:30], '-', color='blue', label='True-X')
            axes[1].plot(steps, pred_sample[:30], '--', color='blue', marker='o', markersize=2, label='Pred-X')
            axes[1].plot(steps, true_sample[30:], '-', color='red', label='True-Y')
            axes[1].plot(steps, pred_sample[30:], '--', color='red', marker='o', markersize=2, label='Pred-Y')
            axes[1].set_xlabel("Step Index")
            axes[1].set_ylabel("Force")
            axes[1].set_title(f"{label} Prediction - Sample {sample_id}")
            axes[1].legend()

            # Save & close
            fig.tight_layout()
            fig.savefig(os.path.join(epoch_dir, f"sample_{sample_id}.png"), dpi=300)
            plt.close(fig)
            sample_id += 1



class KirigamiDataset(Dataset):
    def __init__(self, graph_folder, force_folder, augment=True):
        super().__init__()
        self.graph_folder = graph_folder
        self.force_folder = force_folder
        self.augment = augment

        self.graph_files = sorted([
            f for f in os.listdir(graph_folder)
            if f.endswith(".json") and os.path.exists(os.path.join(force_folder, f))
        ])

    def __len__(self):
        return len(self.graph_files) * (2 if self.augment else 1)

    def __getitem__(self, idx):
        original_idx = idx % len(self.graph_files)
        is_augmented = self.augment and (idx >= len(self.graph_files))

        graph_file = self.graph_files[original_idx]
        graph_path = os.path.join(self.graph_folder, graph_file)
        force_path = os.path.join(self.force_folder, graph_file)

        if is_augmented:
            data = augment_graph_and_force(graph_path, force_path)
        else:
            with open(graph_path, 'r') as f:
                graph_data = json.load(f)

            node_features = []
            node_id_map = {}
            for i, node in enumerate(graph_data["nodes"]):
                x, y = node["x"], node["y"]
                node_features.append([x, y])
                node_id_map[node["id"]] = i

            edge_index = [
                [node_id_map[e["source"]], node_id_map[e["target"]]]
                for e in graph_data["edges"]
            ]

            x = torch.tensor(node_features, dtype=torch.float)
            edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()

            y, norm_factor = load_force_data_interp_json(force_path)
            if y is None:
                y = torch.zeros(60, dtype=torch.float)
                norm_factor = 1.0

            data = Data(x=x, edge_index=edge_index, y=y)
            data.norm_factor = norm_factor

        return data

# -----------------------------
# 6️⃣ Train & Eval
# -----------------------------
def train_one_epoch(model, loader, device, optimizer, loss_fn):
    model.train()
    total_loss = 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        out = model(batch)
        loss = loss_fn(out, batch.y.view(-1, 60).to(device))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def evaluate(model, loader, device, loss_fn):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch)
            loss = loss_fn(out, batch.y.view(-1, 60).to(device))
            total_loss += loss.item()
    return total_loss / len(loader)

# -----------------------------
# 7️⃣ Main Training Loop (with loss logging)
# -----------------------------

from collections import defaultdict

def main():

    # === Configuration ===
    graph_folder = "gnn_graphs_normal"
    force_folder = "training_data_force_disp_filtered_p5p95_both"
    use_augmentation = True  # Toggle to enable/disable data augmentation
    max_epochs = 800
    batch_size = 64
    learning_rate = 0.002
    log_path = "training_loss_GNN_real.txt"

    # === Angle categories and sample limits ===
    angle_config = {
        "angle0_360": 500,
        "angle0_15": 100,
        "angle15_30": 100,
        "angle30_45": 100,
        "angle 0-360": 200,
        "angle 0-15": 50,
        "angle 15-30": 50,
        "angle 30-45": 50
    }

    angle_pattern = re.compile(r"(angle\d+_\d+|angle \d+-\d+)")
    grouped_files = defaultdict(list)

    # === Match files with .json extension ===
    all_files = sorted([f for f in os.listdir(graph_folder) if f.endswith(".json")])
    total_missing = 0

    for f in all_files:
        match = angle_pattern.search(f)  # match angle group anywhere in name
        if not match:
            continue
        angle_key = match.group(0)
        if angle_key in angle_config:
            force_path = os.path.join(force_folder, f)
            if os.path.exists(force_path):
                grouped_files[angle_key].append(f)
            else:
                #print(f"⚠️  Missing force file for: {f}")
                total_missing += 1

    # === Select files according to angle_config ===
    selected_files = []
    for angle_key, max_count in angle_config.items():
        files = grouped_files[angle_key]
        selected = files[:min(len(files), max_count)]
        selected_files.extend(selected)

    # === Print summary ===
    print("\n=== Matching File Counts by Angle Category ===")
    for angle_key in angle_config:
        print(f"{angle_key}: {len(grouped_files[angle_key])} available")

    num_original = len(selected_files)
    num_augmented = num_original if use_augmentation else 0
    total_samples = num_original + num_augmented

    print("\n=== Dataset Summary ===")
    print(f"Original samples:   {num_original}")
    print(f"Augmented samples:  {num_augmented}")
    print(f"Total samples:      {total_samples}")
    print(f"Total missing force files skipped: {total_missing}")
    print("=============================================")

    # === Load dataset ===
    dataset = KirigamiDataset(graph_folder, force_folder, augment=use_augmentation)
    dataset.graph_files = selected_files  # restrict to verified & matched pairs

    # === Train/test split ===
    subset, _ = train_test_split(dataset, train_size=int(len(dataset) * 0.99), random_state=12)
    train_set, test_set = train_test_split(subset, test_size=0.2, random_state=20)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    # === Initialize model ===
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = KirigamiGNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = torch.nn.MSELoss()

    # === Loss log file ===
    with open(log_path, "w") as f:
        f.write("Epoch\tTrain Loss\tTest Loss\n")

    # === Training loop ===
    for epoch in range(1, max_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, device, optimizer, loss_fn)
        test_loss = evaluate(model, test_loader, device, loss_fn)

        print(f"Epoch {epoch}: Train Loss = {train_loss:.6f}, Test Loss = {test_loss:.6f}")
        with open(log_path, "a") as f:
            f.write(f"{epoch}\t{train_loss:.6f}\t{test_loss:.6f}\n")

        if epoch % 50 == 0:
            visualize_microstructure_and_force(model, train_loader, test_loader, epoch)

    # === Save model ===
    torch.save(model.state_dict(), "kirigami_gnn_real.pth")
    print("✅ Training complete. Model saved to 'kirigami_gnn_real.pth'")





if __name__ == '__main__':
    main()
