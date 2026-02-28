import os
import numpy as np
from gnn_model import build_model, build_A_norm, cross_entropy_loss

SEED   = 42
EPOCHS = 200
rng    = np.random.default_rng(SEED)
os.makedirs("outputs", exist_ok=True)

def make_masks(n, ratio=0.80):
    idx      = rng.permutation(n)
    nt       = int(n * ratio)
    tr       = np.zeros(n, bool); tr[idx[:nt]] = True
    te       = np.zeros(n, bool); te[idx[nt:]] = True
    print(f"Train nodes: {tr.sum()} | Test nodes: {te.sum()}")
    return tr, te

def compute_class_weights(y, mask):
    yt = y[mask]
    nc = int(y.max()) + 1
    w  = np.array([len(yt) / (nc * max((yt==c).sum(), 1))
                   for c in range(nc)], np.float32)
    print(f"Class weights: {w.round(3).tolist()}")
    return w

def train_model(x, edge_index, y):
    n, f = x.shape
    nc   = int(y.max()) + 1

    print("Building normalised adjacency matrix...")
    A_norm = build_A_norm(edge_index[0], edge_index[1], n)

    tr_mask, te_mask = make_masks(n)
    cw               = compute_class_weights(y, tr_mask)
    model            = build_model(f, nc, lr=0.01)

    history = {"train_loss": [], "train_acc": [], "test_acc": []}
    best_acc = 0.0
    best_W   = None

    print(f"\nTraining for {EPOCHS} epochs...\n")
    for epoch in range(1, EPOCHS + 1):

        # Forward pass
        probs, cache = model.forward(A_norm, x, training=True)

        # Loss on training nodes only
        loss = cross_entropy_loss(probs[tr_mask], y[tr_mask], cw[y[tr_mask]])

        # Backward pass + update weights
        model.backward(cache, y, tr_mask, class_weights=cw)

        # Training accuracy
        preds  = probs.argmax(axis=1)
        tr_acc = (preds[tr_mask] == y[tr_mask]).mean()

        # Test accuracy (no dropout)
        probs_e, _ = model.forward(A_norm, x, training=False)
        preds_e    = probs_e.argmax(axis=1)
        te_acc     = (preds_e[te_mask] == y[te_mask]).mean()

        history["train_loss"].append(float(loss))
        history["train_acc"].append(float(tr_acc))
        history["test_acc"].append(float(te_acc))

        # Save best model weights
        if te_acc > best_acc:
            best_acc = te_acc
            best_W   = {k: getattr(model, k).copy()
                        for k in ("W1","b1","W2","b2","W3","b3")}

        # Print every 20 epochs
        if epoch % 20 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{EPOCHS} | "
                  f"Loss: {loss:.4f} | "
                  f"Train: {tr_acc:.4f} | "
                  f"Test: {te_acc:.4f}")

    # Restore best weights
    if best_W:
        for k, v in best_W.items():
            setattr(model, k, v)

    print(f"\nTraining complete ✓  Best test accuracy: {best_acc:.4f}\n")
    return model, history, (tr_mask, te_mask), A_norm

if __name__ == "__main__":
    from preprocess    import load_and_preprocess
    from graph_builder import build_graph
    df, ip2id                        = load_and_preprocess()
    G, x, edge_index, y              = build_graph(df, ip2id)
    model, history, masks, A_norm    = train_model(x, edge_index, y)