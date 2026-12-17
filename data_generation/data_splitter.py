import os
import shutil
import numpy as np

np.random.seed(14)  # for reproducibility

base_path = "/mnt/p/11212716-026-newmarkai/data_moving"
split_fractions = {"testing": 0.15, "validation": 0.15}  # training gets the remainder

# sorted so the seeded shuffle gives the same split regardless of filesystem listing order
files = sorted(os.listdir(base_path), key=lambda x: int(x.split('_')[1]))
nb_files = len(files)

shuffled = np.random.permutation(files)

splits = {}
start = 0
for name, fraction in split_fractions.items():
    count = int(np.floor(fraction * nb_files))
    splits[name] = shuffled[start:start + count]
    start += count
splits["training"] = shuffled[start:]

for name, names in splits.items():
    out_dir = os.path.join(base_path, name)
    os.makedirs(out_dir, exist_ok=True)
    for f in names:
        shutil.move(os.path.join(base_path, f), os.path.join(out_dir, f))
    print(f"{name}: {len(names)} files")
