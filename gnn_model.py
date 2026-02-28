import numpy as np

SEED = 42
rng  = np.random.default_rng(SEED)

# ── Activation functions ───────────────────────────────────
def relu(x):
    return np.maximum(0, x)

def relu_grad(x):
    return (x > 0).astype(np.float32)

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)  # stability trick
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

# ── Loss function ──────────────────────────────────────────
def cross_entropy_loss(probs, y_true, weights=None):
    n     = len(y_true)
    eps   = 1e-9
    log_p = np.log(probs[np.arange(n), y_true] + eps)
    if weights is not None:
        w = weights[y_true]
        return -(w * log_p).sum() / w.sum()
    return -log_p.mean()

# ── Normalised adjacency matrix ────────────────────────────
def build_A_norm(src, dst, n_nodes):
    A = np.zeros((n_nodes, n_nodes), np.float32)
    A[src, dst] = 1.0
    A[dst, src] = 1.0              # symmetric
    A += np.eye(n_nodes)           # self-loops
    D_inv_sqrt = np.diag(1.0 / np.sqrt(A.sum(axis=1).clip(1e-8)))
    return D_inv_sqrt @ A @ D_inv_sqrt

# ── Adam optimiser ─────────────────────────────────────────
class AdamParam:
    def __init__(self, shape, lr=0.01):
        self.lr = lr
        self.m  = np.zeros(shape, np.float32)
        self.v  = np.zeros(shape, np.float32)
        self.t  = 0

    def step(self, param, grad):
        b1, b2, eps = 0.9, 0.999, 1e-8
        self.t += 1
        self.m  = b1*self.m + (1-b1)*grad
        self.v  = b2*self.v + (1-b2)*grad**2
        m_hat   = self.m / (1 - b1**self.t)
        v_hat   = self.v / (1 - b2**self.t)
        param  -= self.lr * m_hat / (np.sqrt(v_hat) + eps)
        return param

# ── GCN Model ──────────────────────────────────────────────
class GCNClassifier:
    def __init__(self, in_channels, hidden1=64,
                 hidden2=32, num_classes=2, dropout=0.3, lr=0.01):
        self.dropout = dropout

        def xavier(r, c):
            return rng.normal(0, np.sqrt(2/(r+c)), (r,c)).astype(np.float32)

        # Weights & biases for 3 layers
        self.W1 = xavier(in_channels, hidden1); self.b1 = np.zeros(hidden1, np.float32)
        self.W2 = xavier(hidden1, hidden2);     self.b2 = np.zeros(hidden2, np.float32)
        self.W3 = xavier(hidden2, num_classes); self.b3 = np.zeros(num_classes, np.float32)

        # Adam optimiser for each parameter
        self.opt = {k: AdamParam(getattr(self, k).shape, lr=lr)
                    for k in ("W1","b1","W2","b2","W3","b3")}

        total = sum(getattr(self,k).size for k in ("W1","b1","W2","b2","W3","b3"))
        print(f"GCNClassifier ready | trainable params: {total:,}")

    def forward(self, A_norm, X, training=False):
        # Layer 1: aggregate neighbours → linear → ReLU → dropout
        AX = A_norm @ X
        Z1 = AX @ self.W1 + self.b1
        H1 = relu(Z1)
        if training:
            mask1 = (rng.random(H1.shape) > self.dropout).astype(np.float32)
            H1   *= mask1 / (1 - self.dropout + 1e-9)
        else:
            mask1 = np.ones_like(H1)

        # Layer 2: aggregate neighbours → linear → ReLU → dropout
        AH1 = A_norm @ H1
        Z2  = AH1 @ self.W2 + self.b2
        H2  = relu(Z2)
        if training:
            mask2 = (rng.random(H2.shape) > self.dropout).astype(np.float32)
            H2   *= mask2 / (1 - self.dropout + 1e-9)
        else:
            mask2 = np.ones_like(H2)

        # Output layer: linear → softmax
        Z3    = H2 @ self.W3 + self.b3
        probs = softmax(Z3)

        cache = dict(X=X, AX=AX, Z1=Z1, H1=H1, mask1=mask1,
                     AH1=AH1, Z2=Z2, H2=H2, mask2=mask2,
                     Z3=Z3, probs=probs, A_norm=A_norm)
        return probs, cache

    def backward(self, cache, y_true, mask, class_weights=None):
        n = mask.sum()
        A = cache["A_norm"]

        # Output layer gradient
        dZ3 = cache["probs"].copy()
        dZ3[np.arange(len(y_true)), y_true] -= 1
        dZ3 /= n
        if class_weights is not None:
            dZ3 *= class_weights[y_true][:, None]

        dZ3_m = np.zeros_like(dZ3)
        dZ3_m[mask] = dZ3[mask]

        dW3 = cache["H2"].T @ dZ3_m
        db3 = dZ3_m.sum(axis=0)
        dH2 = dZ3_m @ self.W3.T

        # Layer 2 gradient
        dH2 *= cache["mask2"]
        dZ2  = dH2 * relu_grad(cache["Z2"])
        dW2  = cache["AH1"].T @ dZ2
        db2  = dZ2.sum(axis=0)
        dH1  = (A.T @ dZ2) @ self.W2.T

        # Layer 1 gradient
        dH1 *= cache["mask1"]
        dZ1  = dH1 * relu_grad(cache["Z1"])
        dW1  = cache["AX"].T @ dZ1
        db1  = dZ1.sum(axis=0)

        # Adam update for all parameters
        for name, grad in [("W1",dW1),("b1",db1),
                            ("W2",dW2),("b2",db2),
                            ("W3",dW3),("b3",db3)]:
            setattr(self, name,
                    self.opt[name].step(getattr(self, name), grad))

    def predict(self, A_norm, X):
        probs, _ = self.forward(A_norm, X, training=False)
        return probs.argmax(axis=1)

def build_model(in_channels, num_classes=2, lr=0.01):
    return GCNClassifier(in_channels=in_channels,
                         num_classes=num_classes, lr=lr)