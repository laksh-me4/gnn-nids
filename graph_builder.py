import numpy as np
import networkx as nx

def build_graph(df, ip2id):
    n = len(ip2id)
    id2ip = {v: k for k, v in ip2id.items()}
    print(f"Building graph with {n} nodes...")

    # Aggregate features per node (IP address)
    feat   = np.zeros((n, 6), np.float32)
    counts = np.zeros(n, np.float32)

    for _, row in df.iterrows():
        s, d = int(row.src_ip_enc), int(row.dst_ip_enc)
        for node in (s, d):
            feat[node, 0] += 1                          # total connections
            feat[node, 1] += row.packet_count           # total packets
            feat[node, 2] += row.byte_count             # total bytes
            feat[node, 3] += row.duration               # duration (avg later)
            feat[node, 4]  = max(feat[node,4], row.protocol_enc)  # protocol diversity
            feat[node, 5] += row.label_enc              # attack count
            counts[node]  += 1

    # Convert totals to averages where needed
    safe = np.where(counts > 0, counts, 1.0)
    feat[:, 3] /= safe   # avg duration
    feat[:, 5] /= safe   # attack ratio (0 to 1)

    # Normalise all features to [0,1]
    for c in range(6):
        lo, hi = feat[:, c].min(), feat[:, c].max()
        if hi > lo:
            feat[:, c] = (feat[:, c] - lo) / (hi - lo)

    # Node label: 1 if IP was involved in any attack
    labels = (feat[:, 5] > 0).astype(np.int64)
    print(f"Node labels — benign: {(labels==0).sum()} | attack: {(labels==1).sum()}")

    # Build edge list (unique src→dst pairs, no self-loops)
    edge_set = {(int(r.src_ip_enc), int(r.dst_ip_enc))
                for _, r in df.iterrows()
                if int(r.src_ip_enc) != int(r.dst_ip_enc)}
    src_arr = np.array([s for s,_ in edge_set], np.int64)
    dst_arr = np.array([d for _,d in edge_set], np.int64)
    edge_index = np.stack([src_arr, dst_arr])

    # Build NetworkX graph (for visualisation later)
    G = nx.DiGraph()
    for nid in range(n):
        G.add_node(nid, ip=id2ip[nid], label=int(labels[nid]))
    for s, d in edge_set:
        G.add_edge(s, d)

    print(f"Graph ready — nodes: {n} | edges: {len(edge_set)}")
    print("Graph construction done ✓\n")
    return G, feat, edge_index, labels

if __name__ == "__main__":
    from preprocess import load_and_preprocess
    df, ip2id = load_and_preprocess()
    G, feat, edge_index, labels = build_graph(df, ip2id)
    print("Node features shape:", feat.shape)
    print("Edge index shape:", edge_index.shape)
    print("Labels:", labels)