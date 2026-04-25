import json
from pathlib import Path


def load_products(json_path):
    path = Path(json_path)
    if path.exists():
        with open(path) as f:
            products = json.load(f)
    else:
        products = []

    print(f"Loaded {len(products)} items")
    return products[1:]
