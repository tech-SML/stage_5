import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score

dataset_name = "citeseer"

node_file = "citeseer/node"
link_file = "citeseer/link"

# Load nodes
node_ids = []
features = []
labels = []

with open(node_file, "r") as f:
    for line in f:
        parts = line.strip().split()

        node_ids.append(parts[0])
        features.append([float(x) for x in parts[1:-1]])
        labels.append(parts[-1])

# Encode labels
unique_labels = sorted(list(set(labels)))
label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}

y = np.array([label_to_idx[label] for label in labels])

# Node id mapping
id_map = {node_id: idx for idx, node_id in enumerate(node_ids)}

# Build adjacency matrix
num_nodes = len(node_ids)

A = np.zeros((num_nodes, num_nodes), dtype=np.float32)

with open(link_file, "r") as f:
    for line in f:
        src, dst = line.strip().split()

        if src in id_map and dst in id_map:
            i = id_map[src]
            j = id_map[dst]

            A[i, j] = 1
            A[j, i] = 1

# Add self loops
A = A + np.eye(num_nodes)

# Normalize adjacency matrix
D = np.diag(np.power(A.sum(axis=1), -0.5))
A_norm = D @ A @ D

# Convert to tensors
X = torch.FloatTensor(features)
Y = torch.LongTensor(y)
A_norm = torch.FloatTensor(A_norm)

# Train/Test Split
np.random.seed(42)

train_idx_list = []
test_idx_list = []

num_classes = len(unique_labels)

for class_id in range(num_classes):
    class_indices = np.where(y == class_id)[0]
    np.random.shuffle(class_indices)

    train_idx_list.extend(class_indices[:20])       # 20 per class
    test_idx_list.extend(class_indices[220:420])    # 200 per class

train_idx = torch.LongTensor(train_idx_list)
test_idx = torch.LongTensor(test_idx_list)

# GCN Layer
class GCNLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x, adj):
        x = torch.matmul(adj, x)
        x = self.linear(x)
        return x

# GCN Model
class GCN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()

        self.gcn1 = GCNLayer(input_dim, hidden_dim)
        self.gcn2 = GCNLayer(hidden_dim, output_dim)

    def forward(self, x, adj):
        x = self.gcn1(x, adj)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)

        x = self.gcn2(x, adj)

        return x

# Create Model
model = GCN(
    input_dim=X.shape[1],
    hidden_dim=64,
    output_dim=len(unique_labels)
)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)

# Training
epochs = 80

loss_history = []

for epoch in range(epochs):

    model.train()

    optimizer.zero_grad()

    output = model(X, A_norm)

    loss = criterion(
        output[train_idx],
        Y[train_idx]
    )

    loss.backward()
    optimizer.step()

    loss_history.append(loss.item())

    if epoch % 10 == 0:
        print(
            f"Epoch {epoch:03d} | Loss = {loss.item():.4f}"
        )

# Testing
model.eval()

with torch.no_grad():

    logits = model(X, A_norm)

    predictions = logits[test_idx].argmax(dim=1)

    accuracy = (
        (predictions == Y[test_idx])
        .float()
        .mean()
        .item()
    )

    precision = precision_score(
        Y[test_idx].cpu(),
        predictions.cpu(),
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        Y[test_idx].cpu(),
        predictions.cpu(),
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        Y[test_idx].cpu(),
        predictions.cpu(),
        average="macro",
        zero_division=0
    )

print("\nTest Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

# Plot Loss
plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("GCN Training Loss")

plt.savefig("citeseer_gcn_loss.png")

print("\nSaved: citeseer_gcn_loss.png")