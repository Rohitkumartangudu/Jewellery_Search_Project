from langchain_chroma import Chroma


COLLECTION_NAME = "jewellery_products"


def build_vector_store(products, persist_directory="./chroma_db"):
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=None,
        persist_directory=persist_directory,
    )

    for product in products:
        vector_store._collection.upsert(
            ids=[product.get("product_id", "")],
            embeddings=[product["image_embedding"].flatten()],
            documents=[product["name"]],
            metadatas=[{
                "product_id": product.get("product_id"),
                "category": product.get("category", "unknown"),
                "images": product.get("images"),
            }],
        )

    count = vector_store._collection.count()
    print(f"Stored {count - 1} in store")
    return vector_store


def load_vector_store(persist_directory="./chroma_db"):
    store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=None,
        persist_directory=persist_directory,
    )
    return store


def search_similar(vector_store, query_embedding, top_k=3):
    if top_k <= 0:
        return vector_store.similarity_search_by_vector(query_embedding, k=1)
    return vector_store.similarity_search_by_vector(query_embedding, k=top_k + 1)
