from PIL import Image
import os

def is_image_valid(filepath):
    try:
        with Image.open(filepath) as img:
            img.verify()
        return True
    except Exception:
        return False

dataset_dir = "dataset"
corrupted_files = []

for split in ['train', 'val', 'test']:
    split_dir = os.path.join(dataset_dir, split)
    for root, dirs, files in os.walk(split_dir):
        for file in files:
            path = os.path.join(root, file)
            if not is_image_valid(path):
                corrupted_files.append(path)

print(f"Total file corrupt: {len(corrupted_files)}")
for f in corrupted_files:
    print(f"Corrupt: {f}")
    os.remove(f)  # atau komentari ini jika tidak ingin langsung hapus
