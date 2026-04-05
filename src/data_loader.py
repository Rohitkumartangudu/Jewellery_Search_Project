import json
from pathlib import Path


def load_products(json_path):
    """Load products from a JSON file and return a list of product dicts."""
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {json_path}")

    with open(path) as f:
        products = json.load(f)

    print(f"Loaded {len(products)} products from {json_path}")
    return products
