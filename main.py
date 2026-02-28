import time

def banner(title):
    print(f"\n{'═'*50}")
    print(f"  {title}")
    print(f"{'═'*50}")

def main():
    t0 = time.time()

    banner("STEP 1 — Data Preprocessing")
    from preprocess import load_and_preprocess
    df, ip2id = load_and_preprocess()

    banner("STEP 2 — Graph Construction")
    from graph_builder import build_graph
    G, x, edge_index, y = build_graph(df, ip2id)

    banner("STEP 3 — Model Training")
    from train import train_model
    model, history, (tr_mask, te_mask), A_norm = train_model(x, edge_index, y)

    banner("STEP 4 — Evaluation")
    from evaluate import evaluate_model
    metrics = evaluate_model(model, A_norm, x, y, te_mask)

    banner("STEP 5 — Visualisation")
    from visualize import plot_training_curves, plot_subgraph
    plot_training_curves(history)
    plot_subgraph(G, y, ip2id)

    banner(f"PIPELINE COMPLETE ✓  ({time.time()-t0:.1f}s)")
    print(f"  Accuracy  : {metrics['accuracy']:.4f}")
    print(f"  Precision : {metrics['precision']:.4f}")
    print(f"  Recall    : {metrics['recall']:.4f}")
    print(f"  F1-Score  : {metrics['f1']:.4f}")
    print(f"\n  Check your outputs/ folder for:")
    print(f"  • confusion_matrix.png")
    print(f"  • training_curves.png")
    print(f"  • subgraph.png")
    print('═'*50)

if __name__ == "__main__":
    main()