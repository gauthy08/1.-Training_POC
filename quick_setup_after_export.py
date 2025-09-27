import zipfile
from pathlib import Path
import shutil

# 1. ZIP entpacken
with zipfile.ZipFile('first_test_run_poc.zip', 'r') as zip_ref:
    zip_ref.extractall('cvat_data')

# 2. Schnell-Check was drin ist
cvat_path = Path('cvat_data')
images = list(cvat_path.glob('*.jpg')) + list(cvat_path.glob('*.png'))
labels = list(cvat_path.glob('*.txt'))

print(f"Gefunden: {len(images)} Bilder, {len(labels)} Label-Dateien")

# 3. Klassennamen checken
with open(cvat_path / 'obj.names', 'r') as f:
    classes = f.read().splitlines()
    print(f"Klassen: {classes}")