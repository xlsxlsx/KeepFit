"""Top-level Dataset class so Windows DataLoader workers can import it."""
from pathlib import Path
from PIL import Image, ImageOps
from torch.utils.data import Dataset


class FoodDataset(Dataset):
    def __init__(self, root, rows, transform):
        self.root = Path(root).resolve()
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        file = (self.root / row['path']).resolve()
        if not file.is_relative_to(self.root):
            raise ValueError('Sample path escapes data directory.')
        with Image.open(file) as image:
            tensor = self.transform(ImageOps.exif_transpose(image).convert('RGB'))
        return tensor, int(row['label'])
