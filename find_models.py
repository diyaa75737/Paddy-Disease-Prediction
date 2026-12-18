
import os

folders = [
    os.path.expanduser("~/Downloads"),
    os.path.expanduser("~/Desktop"),
    os.path.expanduser("~/Documents")
]

print("Searching for .pth files...\n")

for folder in folders:
    if os.path.exists(folder):
        for root, dirs, files in os.walk(folder):
            for filename in files:
                if filename.lower().endswith(".pth"):
                    path = os.path.join(root, filename)
                    size = os.path.getsize(path) / (1024 * 1024)

                    print("Name:", filename)
                    print("Path:", path)
                    print("Size:", round(size, 2), "MB")
                    print("------------------------")

print("Search completed.")
