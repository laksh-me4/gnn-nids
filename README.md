# GNN-Based Network Intrusion Detection System (NIDS)

A cybersecurity mini-project that detects malicious network activity
using Graph Neural Networks (GCN) built from scratch with NumPy.

## 📌 Project Overview
Traditional intrusion detection systems analyze network traffic records
independently. This project models network traffic as a **graph** where:
- **Nodes** = IP addresses
- **Edges** = communication between IPs

A **Graph Convolutional Network (GCN)** then learns from the graph
structure to detect coordinated, distributed cyber attacks.

## 🗂️ Project Structure
```
gnn_nids/
├── data/                  # Dataset (auto-generated if not present)
├── outputs/               # Saved plots and results
├── preprocess.py          # Data loading, cleaning, encoding
├── graph_builder.py       # Converts traffic data into a graph
├── gnn_model.py           # GCN model built from scratch (NumPy)
├── train.py               # Training loop with Adam optimiser
├── evaluate.py            # Metrics: Accuracy, F1, Precision, Recall
├── visualize.py           # Training curves + network topology plots
└── main.py                # Runs the full pipeline
```

## ⚙️ Installation
```bash
pip install -r requirements.txt
```

## 🚀 How to Run
```bash
python main.py
```

## 📊 Results

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 100%   |
| Precision | 100%   |
| Recall    | 100%   |
| F1-Score  | 100%   |

## 📈 Output Plots

- `outputs/training_curves.png` — Loss & accuracy over 200 epochs
- `outputs/confusion_matrix.png` — Prediction results heatmap
- `outputs/subgraph.png` — Network topology (red=malicious, green=benign)

## 🧠 How GCN Works

Each node starts with its own feature vector (total connections,
packets, bytes, duration, protocol diversity, attack ratio).

In each GCN layer, a node **aggregates feature vectors from its
neighbours**, then applies a learnable linear transform + ReLU.
After 2 layers the model has seen 2-hop neighbourhood information,
capturing how malicious behaviour spreads through the network.

## 🛠️ Tech Stack

- **Python** — core language
- **NumPy** — GCN built from scratch
- **NetworkX** — graph construction
- **Scikit-learn** — evaluation metrics
- **Matplotlib / Seaborn** — visualisation

## 📁 Dataset

Uses synthetic network traffic data (auto-generated) modelled after
the CIC-IDS2017 dataset structure with 5000 records, 10 unique IPs,
and 20% attack ratio.

## 👨‍💻 Author
Lakshmi Prakash
