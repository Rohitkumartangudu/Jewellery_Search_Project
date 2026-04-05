# Jewellery Search Project

Multimodal image-based similarity search for jewellery products using CLIP embeddings and Chroma vector store.

Given a product image (URL or local file), the system returns the top-K most visually similar products from the catalogue.

---

## How it works

1. Each product's images are encoded using **OpenAI CLIP** (`clip-vit-base-patch32`).
2. Multiple image embeddings per product are averaged into a single vector.
3. Vectors are stored in a **Chroma** vector database (persisted to disk).
4. At search time, a query image is embedded using the same CLIP model and the nearest neighbours are retrieved.

---

## Project Structure

```
jewellery_search_project/
├── data/
│   └── jewellery_products_subset.json   # 200 jewellery products (id, name, category, images)
├── src/
│   ├── __init__.py
│   ├── data_loader.py      # Load products from JSON
│   ├── embeddings.py       # CLIP model loading and embedding generation
│   └── vector_store.py     # Chroma vector store build / load / search
├── build_index.py          # One-time script: embed all products and build the index
├── search.py               # Search by image URL or local path
├── requirements.txt
└── README.md
```

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Usage

### Step 1 — Build the index (run once)

```bash
python build_index.py --data data/jewellery_products_subset.json --db ./chroma_db
```

This downloads images, generates CLIP embeddings for all 200 products, and saves the Chroma database to `./chroma_db`.

### Step 2 — Search by image

You can pass either an image URL or a local file path — not both.

**Search by URL:**
```bash
python search.py --image "https://cdn.shopify.com/s/files/1/0944/6123/1389/files/2822CJS.jpg" --top_k 3
```

**Search by local file:**
```bash
python search.py --local "/path/to/ring.jpg" --top_k 3
```

Example output:

```
Top 3 results for: /path/to/ring.jpg

  1. Classic Charm Gold Chain - Mia by Tanishq
     Category : Chains
     Product ID: 9883604582685
     Image     : https://cdn.shopify.com/.../2822CJS.jpg

  2. Sleek Elegant Gold Chain - Mia by Tanishq
     Category : Chains
     ...
```

---

## Data

`data/jewellery_products_subset.json` — 200 products scraped from Mia by Tanishq.

Each product has:

| Field        | Description                        |
|--------------|------------------------------------|
| `product_id` | Unique product identifier          |
| `name`       | Product name                       |
| `category`   | e.g. Chains, Rings, Earrings       |
| `images`     | List of image URLs                 |
