import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

SEED = 42
np.random.seed(SEED)

def generate_synthetic_data(save_path="data/network_traffic.csv"):
    print("Generating synthetic network traffic data...")
    ip_pool = [f"192.168.0.{i}" for i in range(1, 11)]
    rng = np.random.default_rng(SEED)

    n_benign = 4000
    n_attack = 1000

    def make_flows(n, is_attack):
        scale = 5.0 if is_attack else 1.0
        return pd.DataFrame({
            "src_ip"       : rng.choice(ip_pool, n),
            "dst_ip"       : rng.choice(ip_pool, n),
            "protocol"     : rng.choice(["TCP","UDP","ICMP"], n, p=[0.6,0.3,0.1]),
            "packet_count" : rng.exponential(50*scale, n).clip(1,5000).astype(int),
            "byte_count"   : rng.exponential(5000*scale, n).clip(40,1000000).astype(int),
            "duration"     : rng.uniform(0.001, 60.0, n).round(4),
            "label"        : "Attack" if is_attack else "BENIGN",
        })

    df = pd.concat([make_flows(n_benign, False),
                    make_flows(n_attack, True)], ignore_index=True)
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    df.to_csv(save_path, index=False)
    print(f"Data saved to {save_path} — {n_benign} benign | {n_attack} attack")
    return df

def load_and_preprocess(csv_path="data/network_traffic.csv"):
    if not os.path.exists(csv_path):
        df = generate_synthetic_data(save_path=csv_path)
    else:
        df = pd.read_csv(csv_path)
        print(f"Loaded {csv_path} — shape: {df.shape}")

    df = df[["src_ip","dst_ip","protocol","packet_count",
             "byte_count","duration","label"]].copy()
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)

    # Encode protocol (TCP/UDP/ICMP → 0/1/2)
    df["protocol_enc"] = LabelEncoder().fit_transform(df["protocol"])

    # Encode IPs as integer node IDs
    all_ips = pd.concat([df["src_ip"], df["dst_ip"]]).unique()
    ip2id   = {ip: idx for idx, ip in enumerate(sorted(all_ips))}
    df["src_ip_enc"] = df["src_ip"].map(ip2id)
    df["dst_ip_enc"] = df["dst_ip"].map(ip2id)

    # Label: 0 = BENIGN, 1 = Attack
    df["label_enc"] = (df["label"].str.strip() != "BENIGN").astype(int)

    # Normalise numbers to [0,1]
    scaler = MinMaxScaler()
    df[["packet_count","byte_count","duration"]] = scaler.fit_transform(
        df[["packet_count","byte_count","duration"]])

    print(f"Unique IPs: {len(ip2id)} | BENIGN: {(df.label_enc==0).sum()} | Attack: {(df.label_enc==1).sum()}")
    print("Preprocessing done ✓\n")

    out_cols = ["src_ip_enc","dst_ip_enc","protocol_enc",
                "packet_count","byte_count","duration","label_enc"]
    return df[out_cols], ip2id

if __name__ == "__main__":
    df, ip2id = load_and_preprocess()
    print(df.head())