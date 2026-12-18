
import timm
from torchvision import transforms

NUM_CLASSES = 6

CLASS_NAMES = [
    "Bacterial Leaf Blight",
    "Brown Spot",
    "Healthy Rice Leaf",
    "Leaf Blast",
    "Rice Hispa",
    "Sheath Blight"
]

def create_model():
    model = timm.create_model(
        "ghostnetv3_100",
        pretrained=False,
        num_classes=NUM_CLASSES
    )
    return model

# Match the preprocessing used in your Colab training code.
# Do NOT add Resize here.
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
