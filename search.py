import argparse
import ast
from src.embeddings import load_model, get_image_embedding
from src.vector_store import load_vector_store, search_similar


def main(db_path, top_k, image_url=None, local_path=None):
    print("Init...")
    processor, model = load_model()

    print("Loading store...")
    vector_store = load_vector_store(persist_directory=db_path)

    print(f"Search top {top_k}...")
    query_embedding = get_image_embedding(model, processor, image_url=image_url, local_path=local_path)
    results = search_similar(vector_store, query_embedding, top_k=top_k)

    if results is None or len(results) == 0:
        print("\nNo results.")
        return

    image_ref = local_path or image_url
    print(f"\nTop results: {image_ref}\n")
    for i, doc in enumerate(results):
        metadata = doc.metadata
        images = metadata.get("images")
        print(f"  {i + 1}. {doc.page_content}")
        print(f"     Category : {metadata.get('category')}")
        print(f"     ID: {metadata.get('product_id')}")
        print(f"     Image: {images[0] if isinstance(images, list) and images else 'N/A'}")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", help="URL of the query image")
    group.add_argument("--local", help="Local file path of the query image")
    parser.add_argument("--db", default="./chroma_db")
    parser.add_argument("--top_k", type=int, default=3)
    args = parser.parse_args()
    main(args.db, args.top_k, image_url=args.image, local_path=args.local)
