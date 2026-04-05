import torch
import requests
import transformers
from PIL import Image
from io import BytesIO


def load_model(model_name="openai/clip-vit-base-patch32"):
    """Load CLIP model and processor from HuggingFace."""
    model = transformers.CLIPModel.from_pretrained(model_name)
    processor = transformers.CLIPProcessor.from_pretrained(model_name)
    return model, processor


def load_pil_image(image_url=None, local_path=None):
    """Load an image from a local path or download it from a URL."""
    if local_path:
        return Image.open(local_path)
    response = requests.get(image_url)
    return Image.open(BytesIO(response.content))


def get_product_embeddings(product_info, model, processor):
    """Generate averaged image embedding and text embedding for a product."""
    image_embeddings = []

    for image_url in product_info["images"]:
        img = load_pil_image(image_url=image_url)
        inputs = processor(
            text=product_info["name"],
            images=img,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        outputs = model(**inputs)
        image_embeddings.append(outputs.image_embeds)

    avg_image_embed = torch.mean(torch.stack(image_embeddings), dim=0)
    return outputs.text_embeds, avg_image_embed


def get_image_embedding(model, processor, image_url=None, local_path=None):
    """Generate a flat list embedding for a single query image (URL or local path)."""
    img = load_pil_image(image_url=image_url, local_path=local_path)
    inputs = processor(
        text="",
        images=img,
        return_tensors="pt",
        padding=True,
        truncation=True,
    )
    outputs = model(**inputs)
    return outputs.image_embeds.detach().numpy().flatten().tolist()
