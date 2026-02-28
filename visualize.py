import os
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.makedirs("outputs", exist_ok=True)

def plot_training_curves(history):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("GNN-NIDS Training Curves", fontsize=15, fontweight="bold")

    # Loss curve
    ax1.plot(epochs, history["train_loss"], color="#E63946", lw=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training Loss")
    ax1.grid(True, linestyle="--", alpha=0.4)

    # Accuracy curves
    ax2.plot(epochs, history["train_acc"], color="#457B9D",
             lw=2, label="Train Accuracy")
    ax2.plot(epochs, history["test_acc"],  color="#2A9D8F",
             lw=2, linestyle="--", label="Test Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Train vs Test Accuracy")
    ax2.set_ylim([0, 1.05])
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig("outputs/training_curves.png", dpi=150)
    plt.close()
    print("Training curves saved → outputs/training_curves.png")

def plot_subgraph(G, y, ip2id, max_nodes=50):
    id2ip  = {v: k for k, v in ip2id.items()}
    sample = random.sample(list(G.nodes()),
                           min(max_nodes, G.number_of_nodes()))
    sub    = G.subgraph(sample).copy()

    # Red = malicious, Green = benign
    colors = ["#E63946" if y[n] == 1 else "#2A9D8F"
              for n in sub.nodes()]
    sizes  = [400 + sub.degree(n) * 80 for n in sub.nodes()]
    lmap   = {n: f".{id2ip[n].split('.')[-1]}"
              if n in id2ip else str(n)
              for n in sub.nodes()}

    pos = nx.spring_layout(sub, seed=SEED, k=1.5)
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.set_title(f"Network Topology ({len(sub)} nodes)",
                 fontsize=14, fontweight="bold")

    nx.draw_networkx_edges(sub, pos, ax=ax,
                           edge_color="#AAAAAA", arrows=True,
                           arrowsize=10, alpha=0.5, width=0.8)
    nx.draw_networkx_nodes(sub, pos, ax=ax,
                           node_color=colors,
                           node_size=sizes, alpha=0.9)
    nx.draw_networkx_labels(sub, pos, labels=lmap, ax=ax,
                            font_size=8, font_color="white",
                            font_weight="bold")
    ax.legend(handles=[
        mpatches.Patch(color="#2A9D8F", label="Benign"),
        mpatches.Patch(color="#E63946", label="Malicious"),
    ], loc="upper left", fontsize=11)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig("outputs/subgraph.png", dpi=150)
    plt.close()
    print("Subgraph saved → outputs/subgraph.png")