# =========================================================
# MGGACM-EfficientNet for Liver Cancer Detection
# Single Cell Full Implementation
# =========================================================

# INSTALL REQUIRED LIBRARIES
# !pip install torch torchvision timm scikit-learn seaborn

# =========================================================
# IMPORT LIBRARIES
# =========================================================
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

import timm

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# =========================================================
# DEVICE
# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using Device:", device)

# =========================================================
# HYPERPARAMETERS
# =========================================================
IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.0001
NUM_CLASSES = 3

# =========================================================
# DATA TRANSFORMS
# =========================================================
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

# =========================================================
# DATASET PATHS
# =========================================================
train_path = "Dataset/train"
val_path = "Dataset/val"
test_path = "Dataset/test"

# =========================================================
# LOAD DATASETS
# =========================================================
train_dataset = ImageFolder(train_path, transform=train_transform)
val_dataset = ImageFolder(val_path, transform=test_transform)
test_dataset = ImageFolder(test_path, transform=test_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print("Classes:", train_dataset.classes)

# =========================================================
# EFFICIENTNET FEATURE EXTRACTOR
# =========================================================
class EfficientNetFeatureExtractor(nn.Module):

    def __init__(self):
        super(EfficientNetFeatureExtractor, self).__init__()

        self.backbone = timm.create_model(
            "efficientnet_b0",
            pretrained=True,
            num_classes=0,
            global_pool='avg'
        )

    def forward(self, x):
        return self.backbone(x)

# =========================================================
# MODIFIED GATED GRAPH ATTENTION
# =========================================================
class ModifiedGatedGraphAttention(nn.Module):

    def __init__(self, input_dim, hidden_dim):
        super(ModifiedGatedGraphAttention, self).__init__()

        self.fc = nn.Linear(input_dim, hidden_dim)

        self.attention = nn.Linear(hidden_dim * 2, 1)

        self.gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )

    def forward(self, x):

        h = self.fc(x)

        batch_size = h.size(0)

        h1 = h.unsqueeze(1).repeat(1, batch_size, 1)
        h2 = h.unsqueeze(0).repeat(batch_size, 1, 1)

        attention_input = torch.cat([h1, h2], dim=-1)

        e = self.attention(attention_input).squeeze(-1)

        attention_weights = F.softmax(e, dim=1)

        graph_features = torch.matmul(attention_weights, h)

        gate = self.gate(graph_features)

        output = gate * graph_features + (1 - gate) * h

        return output

# =========================================================
# CAPSULE NETWORK
# =========================================================
class CapsuleLayer(nn.Module):

    def __init__(self, num_capsules, num_route_nodes,
                 in_channels, out_channels):

        super(CapsuleLayer, self).__init__()

        self.num_capsules = num_capsules
        self.num_route_nodes = num_route_nodes

        self.route_weights = nn.Parameter(
            torch.randn(
                num_capsules,
                num_route_nodes,
                in_channels,
                out_channels
            )
        )

    def squash(self, tensor, dim=-1):

        squared_norm = (tensor ** 2).sum(dim=dim, keepdim=True)

        scale = squared_norm / (1 + squared_norm)

        return scale * tensor / torch.sqrt(squared_norm + 1e-8)

    def forward(self, x):

        x = x.unsqueeze(1).unsqueeze(4)

        priors = torch.matmul(x, self.route_weights)

        logits = torch.zeros(*priors.size()).to(device)

        for i in range(3):

            probs = F.softmax(logits, dim=2)

            outputs = self.squash(
                (probs * priors).sum(dim=2, keepdim=True)
            )

            if i != 2:

                delta_logits = (
                    priors * outputs
                ).sum(dim=-1, keepdim=True)

                logits = logits + delta_logits

        return outputs.squeeze()

# =========================================================
# FULL MGGACM-EfficientNet MODEL
# =========================================================
class MGGACM_EfficientNet(nn.Module):

    def __init__(self, num_classes=3):

        super(MGGACM_EfficientNet, self).__init__()

        self.feature_extractor = EfficientNetFeatureExtractor()

        self.graph_attention = ModifiedGatedGraphAttention(
            input_dim=1280,
            hidden_dim=512
        )

        self.capsule = CapsuleLayer(
            num_capsules=10,
            num_route_nodes=1,
            in_channels=512,
            out_channels=32
        )

        self.classifier = nn.Sequential(
            nn.Linear(320, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        features = self.feature_extractor(x)

        graph_features = self.graph_attention(features)

        graph_features = graph_features.unsqueeze(1)

        capsule_output = self.capsule(graph_features)

        capsule_output = capsule_output.view(
            capsule_output.size(0),
            -1
        )

        output = self.classifier(capsule_output)

        return output

# =========================================================
# INITIALIZE MODEL
# =========================================================
model = MGGACM_EfficientNet(NUM_CLASSES).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# =========================================================
# TRAINING
# =========================================================
train_losses = []
val_accuracies = []

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0

    for images, labels in tqdm(train_loader):

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    epoch_loss = running_loss / len(train_loader)

    train_losses.append(epoch_loss)

    print(f"\nEpoch [{epoch+1}/{EPOCHS}]")
    print(f"Training Loss: {epoch_loss:.4f}")

    # =====================================================
    # VALIDATION
    # =====================================================
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    val_acc = accuracy_score(all_labels, all_preds)

    val_accuracies.append(val_acc)

    print(f"Validation Accuracy: {val_acc*100:.2f}%")

# =========================================================
# TESTING
# =========================================================
model.eval()

all_preds = []
all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# =========================================================
# METRICS
# =========================================================
accuracy = accuracy_score(all_labels, all_preds)

precision = precision_score(
    all_labels,
    all_preds,
    average='weighted'
)

recall = recall_score(
    all_labels,
    all_preds,
    average='weighted'
)

f1 = f1_score(
    all_labels,
    all_preds,
    average='weighted'
)

cm = confusion_matrix(all_labels, all_preds)

# =========================================================
# SPECIFICITY
# =========================================================
specificity = []

for i in range(NUM_CLASSES):

    tp = cm[i, i]

    fn = np.sum(cm[i, :]) - tp

    fp = np.sum(cm[:, i]) - tp

    tn = np.sum(cm) - (tp + fn + fp)

    spec = tn / (tn + fp + 1e-8)

    specificity.append(spec)

avg_specificity = np.mean(specificity)

# =========================================================
# PRINT RESULTS
# =========================================================
print("\n==============================")
print("FINAL PERFORMANCE")
print("==============================")

print(f"Accuracy    : {accuracy*100:.2f}%")
print(f"Precision   : {precision*100:.2f}%")
print(f"Recall      : {recall*100:.2f}%")
print(f"F1-Score    : {f1*100:.2f}%")
print(f"Specificity : {avg_specificity*100:.2f}%")

# =========================================================
# CLASSIFICATION REPORT
# =========================================================
print("\nClassification Report:\n")

print(classification_report(
    all_labels,
    all_preds,
    target_names=[
        "Normal",
        "Benign",
        "Malignant"
    ]
))

# =========================================================
# CONFUSION MATRIX
# =========================================================
plt.figure(figsize=(8,6))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=["Normal", "Benign", "Malignant"],
    yticklabels=["Normal", "Benign", "Malignant"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.show()

# =========================================================
# LOSS GRAPH
# =========================================================
plt.figure(figsize=(10,5))

plt.plot(train_losses, linewidth=3)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss Curve")

plt.grid(True)

plt.show()

# =========================================================
# ACCURACY GRAPH
# =========================================================
plt.figure(figsize=(10,5))

plt.plot(val_accuracies, linewidth=3)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Validation Accuracy Curve")

plt.grid(True)

plt.show()

# =========================================================
# SAVE MODEL
# =========================================================
torch.save(
    model.state_dict(),
    "MGGACM_EfficientNet.pth"
)

print("\nModel Saved Successfully")