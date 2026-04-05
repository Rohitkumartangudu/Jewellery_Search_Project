import argparse
from src.data_loader import load_products
from src.embeddings import load_model, get_product_embeddings
from src.vector_store import build_vector_store


def main(data_path, db_path):
    print("Loading model...")
    model, processor = load_model()

    print("Loading products...")
    products = load_products(data_path)

    print("Generating embeddings (this may take a while)...")
    for i, product in enumerate(products):
        _, image_embed = get_product_embeddings(product, model, processor)
        product["image_embedding"] = image_embed.detach().numpy()
        if (i + 1) % 10 == 0:
            print(f"  Processed {i + 1}/{len(products)} products")

    print("Building vector store...")
    build_vector_store(products, persist_directory=db_path)
    print("Done. Index saved to:", db_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/jewellery_products_subset.json")
    parser.add_argument("--db", default="./chroma_db")
    args = parser.parse_args()
    main(args.data, args.db)
