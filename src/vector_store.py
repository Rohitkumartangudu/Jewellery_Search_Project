from langchain_chroma import Chroma


COLLECTION_NAME = "jewellery_products"


def build_vector_store(products, persist_directory="./chroma_db"):
    """Create and populate a Chroma vector store from product embeddings."""
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=None,
        persist_directory=persist_directory,
    )

    vector_store._collection.upsert(
        ids=[p["product_id"] for p in products],
        embeddings=[p["image_embedding"].flatten().tolist() for p in products],
        documents=[p["name"] for p in products],
        metadatas=[
            {
                "product_id": p["product_id"],
                "category": p["category"],
                "images": str(p["images"]),
            }
            for p in products
        ],
    )

    print(f"Stored {vector_store._collection.count()} products in vector store.")
    return vector_store


def load_vector_store(persist_directory="./chroma_db"):
    """Load an existing Chroma vector store from disk."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=None,
        persist_directory=persist_directory,
    )


def search_similar(vector_store, query_embedding, top_k=3):
    """Return top-k similar products for a given query embedding."""
    return vector_store.similarity_search_by_vector(query_embedding, k=top_k)
