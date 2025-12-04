import torch
from torchvision import transforms
from PIL import Image
from src.model import TrafficSignNet
import matplotlib.pyplot as plt


class_names = {
    0: "Speed limit 20 km/h",
    1: "Speed limit 30 km/h",
    2: "Speed limit 50 km/h",
    3: "Speed limit 60 km/h",
    4: "Speed limit 70 km/h",
    5: "Speed limit 80 km/h",
    6: "End of speed limit 80 km/h",
    7: "Speed limit 100 km/h",
    8: "Speed limit 120 km/h",
    9: "No passing",
    10: "No passing for vehicles over 3.5 tons",
    11: "Right-of-way at intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve left",
    20: "Dangerous curve right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows",
    25: "Construction",
    26: "Traffic signal",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout",
    41: "End of no passing",
    42: "End of no passing by vehicles over 3.5 tons"
}


# 1. Load the model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = TrafficSignNet(num_classes=43)
model.load_state_dict(torch.load("traffic_signs_model.pth", map_location=device))
model.eval().to(device)

# 2. Define transforms
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

# 3. Load image
img_path = "image.png"  # replace with image path to test the model
img = Image.open(img_path).convert("RGB")
input_img = transform(img).unsqueeze(0).to(device)

# 4. Predict
with torch.no_grad():
    outputs = model(input_img)
    _, predicted = torch.max(outputs, 1)

# 5. Show result
plt.imshow(img)
class_id = predicted.item()
class_name = class_names[class_id]
print(f"Predicted class: {class_id} → {class_name}")
plt.title(f"Predicted: {class_id} → {class_name}")
plt.axis("off")
plt.show()
