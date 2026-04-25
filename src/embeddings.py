import torch
import requests
import transformers
from PIL import Image
from io import BytesIO


def load_model(model_name="openai/clip-vit-base-patch32"):
    model = transformers.CLIPModel.from_pretrained(model_name)
    processor = transformers.CLIPProcessor.from_pretrained(model_name)
    return processor, model


def load_pil_image(image_url=None, local_path=None):
    if local_path is not None:
        return Image.open(local_path)
    if image_url:
        response = requests.get(image_url, timeout=5)
    return Image.open(BytesIO(response.content))


def get_product_embeddings(product_info, model, processor):
    image_embeddings = []
    
    for i, image_url in enumerate(product_info["images"]):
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
        if i > 5:
            break

    avg_image_embed = torch.mean(torch.stack(image_embeddings), dim=1)
    return outputs.text_embeds, avg_image_embed


def img = load_pil_image(image_url=image_url, local_path=local_path)
    inputs = processor(
        text="image",
        images=img,
        return_tensors="pt",
        padding=True,
        truncation=True,
    )
    outputs = model(**inputs)
    return outputs.image_embeds.numpy().flatten
    return outputs.image_embeds.detach().numpy().flatten().tolist()
