"""Step 2: choose the products, fetch their photos and make the embeddings.

Run once, in this order:
    python prepare_data.py products
    python prepare_data.py photos
    python prepare_data.py embeddings
"""
import io
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

# The labels come from a Hugging Face copy, because there we can read the text without the photos.
# The photos come one by one from the original Kaggle dataset.
DATASET = "PestoRosso/lamoda-fashion-product-images"
PHOTO_URL = ("https://www.kaggle.com/api/v1/datasets/download/paramaggarwal/fashion-product-images-dataset/"
             "fashion-dataset%2Fimages%2F{}.jpg")
DATA = Path(__file__).parent / "data"
LABELS = DATA / "all_labels.csv"
PRODUCTS = DATA / "products.csv"
LEFT_OUT = DATA / "left_out.csv"  # products with a pattern, a wrong photo or a wrong colour, checked by eye
EMBEDDINGS = DATA / "embeddings.npy"
IMAGES = DATA / "images"

TYPES = ["Shirts", "Tshirts", "Sweaters", "Sweatshirts", "Jackets", "Blazers", "Trousers", "Jeans",
         "Shorts", "Formal Shoes", "Casual Shoes", "Sports Shoes", "Belts", "Watches", "Ties"]
MAX_PER_TYPE = 150

# My palette. Close shades from the dataset are grouped under one main colour.
# Beige, khaki, tan, cream and off white are left out on purpose.
MAIN_COLOURS = {
    "Black": "black",
    "White": "white",
    "Grey": "grey", "Grey Melange": "grey", "Charcoal": "grey",
    "Brown": "brown", "Coffee Brown": "brown", "Mushroom Brown": "brown",
    "Navy Blue": "navy",
    "Burgundy": "burgundy", "Maroon": "burgundy",
}
# Products that look beige in the photo, although the label and the name say something else. Checked by eye.
LOOKS_BEIGE = [27829, 7364, 6486, 39254, 50748, 3804, 30453, 33787, 26788, 48372, 33068, 27626, 44404, 50314,
               15684, 26824, 42251, 42267, 8845, 50747, 22821, 11342]
# Extra colours that I allow only for one type of product.
EXTRA_COLOURS = {
    ("Jeans", "Blue"): "blue", ("Shirts", "Blue"): "blue",
    ("Watches", "Silver"): "silver", ("Watches", "Steel"): "silver",
}
PHOTO_SIZE = (360, 480)
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


def load_labels():
    """Read only the text columns of the dataset (no photos) and keep a copy on disk."""
    if not LABELS.exists():
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem

        fs = HfFileSystem(token=False)
        columns = ["id", "gender", "article_type", "base_color", "usage", "year", "product_display_name"]

        def read(file):
            with fs.open(file) as handle:
                return pq.ParquetFile(handle).read(columns=columns).to_pandas()

        files = sorted(fs.glob(f"datasets/{DATASET}/data/*.parquet"))
        with ThreadPoolExecutor(12) as pool:
            labels = pd.concat(pool.map(read, files), ignore_index=True)
        labels.to_csv(LABELS, index=False)
    return pd.read_csv(LABELS)


def choose_products(labels):
    """Keep menswear in our types and my colours, at most 150 per type, newest first."""
    df = labels.rename(columns={"product_display_name": "name", "article_type": "type", "base_color": "colour"})
    df = df[df.gender.isin(["Men", "Unisex"]) & df.type.isin(TYPES)]
    df = df.dropna(subset=["name", "colour", "usage"])
    df = df[~df.name.str.contains(r"\b(?:kids?|boys?|girls?|women|womens)\b", case=False)]
    # Some beige products are labelled white or brown, but their name gives it away.
    beige = r"\b(?:beige|tan|cream|khaki|ivory|camel|sand|stone|off white)\b"
    df = df[~df.name.str.contains(beige, case=False)]
    df = df.drop_duplicates(subset=["name", "type", "colour"])

    # Keep only my palette, and add the main colour that the rules use.
    df["main_colour"] = [EXTRA_COLOURS.get((t, c), MAIN_COLOURS.get(c)) for t, c in zip(df.type, df.colour)]
    df = df.dropna(subset=["main_colour"])

    # Newest first. Products from the same year are shuffled, always in the same way.
    df = df.sample(frac=1, random_state=1).sort_values("year", ascending=False, kind="stable")

    # Take formal and other products in turn, so formal shirts and trousers are not lost.
    df["turn"] = df.groupby(["type", df.usage == "Formal"]).cumcount()
    df = df.sort_values("turn", kind="stable").groupby("type").head(MAX_PER_TYPE)
    df = df[~df.id.isin(LOOKS_BEIGE)]

    # Keep only plain products, one in each photo. The name often gives a pattern away, the rest I checked by eye.
    pattern = (r"\b(?:strip\w*|check\w*|print\w*|graphic\w*|pattern\w*|plaid|floral|dot\w*|polka|camo\w*|argyle|paisley"
               r"|melange|embro\w*|multi\w*colou?r\w*|panel\w*|logo|slogan|textured|pack of)\b")
    df = df[~df.name.str.contains(pattern, case=False)]
    df = df[~df.id.isin(pd.read_csv(LEFT_OUT).id)]
    return df.sort_values(["type", "id"])[["id", "name", "type", "colour", "main_colour", "usage", "year"]]


def fetch_photo(product_id):
    """Download one photo from Kaggle, shrink it and save it. Returns True when we have the photo."""
    from PIL import Image

    target = IMAGES / f"{product_id}.jpg"
    if target.exists():
        return True
    for attempt in range(4):
        try:
            with urllib.request.urlopen(PHOTO_URL.format(product_id), timeout=30) as reply:
                content = reply.read()
            if content[:2] == b"PK":  # Kaggle sends its largest photos inside a zip file
                with zipfile.ZipFile(io.BytesIO(content)) as archive:
                    content = archive.read(archive.namelist()[0])
            photo = Image.open(io.BytesIO(content)).convert("RGB")
            photo.thumbnail(PHOTO_SIZE)
            photo.save(target, "JPEG", quality=82)
            return True
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return False
            time.sleep(5 * 2 ** attempt)  # the site is busy: wait a little longer each time
        except OSError:
            time.sleep(2)
    return False


def fetch_photos(products):
    """Fetch the photos, eight at a time. Run it again to fetch only the ones still missing."""
    missing = []
    with ThreadPoolExecutor(8) as pool:
        for number, (product_id, ok) in enumerate(zip(products.id, pool.map(fetch_photo, products.id)), 1):
            if not ok:
                missing.append(product_id)
            if number % 100 == 0:
                print(f"{number} of {len(products)} checked, {len(missing)} missing", flush=True)
    print("Finished. Products without a photo:", len(missing), missing[:10])


def make_embeddings(products):
    """Turn each product's text into 384 numbers. Runs on this computer, for free."""
    from fastembed import TextEmbedding

    texts = (products.name + ". " + products.type + ", " + products.colour + ", " + products.main_colour
             + ", " + products.usage)
    return np.array(list(TextEmbedding(EMBEDDING_MODEL).embed(texts.tolist())), dtype=np.float32)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    IMAGES.mkdir(parents=True, exist_ok=True)

    if step == "products":
        products = choose_products(load_labels())
        products.to_csv(PRODUCTS, index=False)
        print(len(products), "products\n")
        print(products.type.value_counts().to_string(), "\n")
        print(products.main_colour.value_counts().to_string())
    elif step == "photos":
        fetch_photos(pd.read_csv(PRODUCTS))
    elif step == "embeddings":
        vectors = make_embeddings(pd.read_csv(PRODUCTS))
        np.save(EMBEDDINGS, vectors)
        print("Saved", vectors.shape)
    else:
        sys.exit(__doc__)
