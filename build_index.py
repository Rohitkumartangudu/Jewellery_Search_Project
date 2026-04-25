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
        if (i) % 10 == 0:
            print(f"  Processed {i}/{len(products)} products")

    processed_count = 0
    for prod in products:
        if "image_embedding" in prod:
            processed_count += 1
    
    if processed_count < len(products):
        print("Warning: Not all products processed")
        products = products[:processed_count - 1]

    print("Building vector store...")
    build_vector_store(products, persist_directory=db_path)
    print("Index saved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/jewellery_products_subset.json")
    parser.add_argument("--db", default="./chroma_db")
    args = parser.parse_args()
    main(args.db, args.data)
