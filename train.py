import torch
import torch.nn as nn
import torch.optim as optim

from src.model import TrafficSignNet
from src.dataset import get_dataloaders



EPOCHS = 5
BATCH_SIZE = 32
LEARNING_RATE = 0.001

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)


# 2. Load the Data
train_loader, val_loader = get_dataloaders(batch_size=BATCH_SIZE)

# Number of classes
num_classes = 43
print("Detected", num_classes, "classes")




# 3. Initialize Model
model = TrafficSignNet(num_classes).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)



# 4. Training
def train_one_epoch(epoch):
    model.train()
    total_loss = 0

    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{EPOCHS} - Training Loss: {avg_loss:.4f}")


# 5. Validation
def validate():
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"Validation Accuracy: {accuracy:.2f}%")
    return accuracy


# 6. Main Loop to save the best model
best_accuracy = 0

for epoch in range(EPOCHS):
    train_one_epoch(epoch)
    accuracy = validate()

    # Save best model
    if accuracy > best_accuracy:
        torch.save(model.state_dict(), "traffic_signs_model.pth")
        best_accuracy = accuracy
        print("✔ Model saved! (new best accuracy)")


print("Training Complete!")
print("Best accuracy:", best_accuracy)
