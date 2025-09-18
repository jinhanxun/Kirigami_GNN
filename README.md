# Kirigami Graph Neural Network (GNNv2)

This repository contains the implementation of a **Graph Neural Network (GNN) model** for predicting the force–displacement response of kirigami microstructures.  
The code is written in **PyTorch Geometric** and processes paired datasets of microstructure graphs and experimental/simulated force–displacement data.

---

## 🔧 Features
- Loads paired **graph (.json)** and **force–displacement (.json)** files.
- Applies **interpolation/extrapolation** to normalize curves (60 points = 30 X + 30 Y).
- Includes **data augmentation**: 90° rotation and swapping force axes.
- Defines a **hybrid GCN + GAT model** (`KirigamiGNN`).
- Supports training, evaluation, and visualization of microstructures with predicted vs. true force curves.
- Saves training logs and visualization figures at fixed intervals.

---

## 📂 Repository Structure
```
.
├── GNNv2.py                   # Main training + model code
├── requirements.txt           # Python dependencies
├── prepare_data.sh            # Script to download and unzip dataset
├── data/                      # Dataset will be placed here
├── figures_GNN_random/        # Auto-generated prediction plots (created during training)
├── training_loss_GNN_real.txt # Training/test loss log (created during training)
└── kirigami_gnn_real.pth      # Trained model checkpoint (created after training)
```

---

## ⚙️ Installation
Clone this repository and install dependencies:
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
```

---

## 📦 Requirements
- Python ≥ 3.9  
- torch ≥ 2.0  
- torch-geometric  
- matplotlib  
- scikit-learn  
- networkx  
- numpy  
- scipy  

Install with:
```bash
pip install -r requirements.txt
```

---

## 📥 Download Dataset
We provide a **toy dataset** with 3 sample graphs and force–displacement curves for testing.  
You can download and prepare the dataset in one step:

```bash
bash prepare_data.sh
```

This will download `kirigami_dataset.zip`, unzip it, and place it into:
```
data/
├── gnn_graphs_normal/
│   ├── sample1.json
│   ├── sample2.json
│   ├── sample3.json
├── training_data_force_disp_filtered_p5p95_both/
    ├── sample1.json
    ├── sample2.json
    ├── sample3.json
```

For real experiments, replace this toy dataset with your full dataset following the same folder structure and file naming rules (matching `.json` filenames in both folders).

---

## ▶️ Usage
Run training with:
```bash
python GNNv2.py
```

During training:
- Training log is saved to `training_loss_GNN_real.txt`.
- Model checkpoint is saved as `kirigami_gnn_real.pth`.
- Visualization figures are saved to `figures_GNN_random/epoch_xxxx/`.

---

## ⚙️ Configuration
Inside `main()` of `GNNv2.py`, you can adjust:
- `max_epochs` (default `2000`)  
- `batch_size` (default `64`)  
- `learning_rate` (default `0.002`)  
- `use_augmentation` (toggle `True/False`)  

---

## 📊 Visualization
Every 50 epochs, the script generates:
- **Microstructure plots** (nodes + edges)
- **Force–displacement comparison** (true vs. predicted)

Saved under:
```
figures_GNN_random/epoch_0050/sample_1.png
...
```

---

## ✨ Citation
If you use this code, please cite the repository:
```
@misc{KirigamiGNN2025,
  author = {Jin, Hanxun},
  title = {Kirigami Graph Neural Network (GNNv2)},
  year = {2025},
  howpublished = {\url{https://github.com/<your-username>/<repo-name>}}
}
```
