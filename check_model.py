
import os
import torch

MODEL_PATH = "Final_model.pth"

print("Checking model file...")

if not os.path.exists(MODEL_PATH):
    print("ERROR: Final_model.pth does not exist.")
else:
    size = os.path.getsize(MODEL_PATH)

    print("File found!")
    print("File size:", round(size / (1024 * 1024), 2), "MB")

    try:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location="cpu"
        )

        print("SUCCESS! Model file can be opened.")
        print("Checkpoint type:", type(checkpoint))

    except Exception as e:
        print("MODEL FILE ERROR:")
        print(e)
