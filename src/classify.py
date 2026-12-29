"""Photo to item type with CLIP, no training needed.

Download the model once (about 156 MB): python src/classify.py
"""
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

FOLDER = Path(__file__).resolve().parent.parent / "models" / "clip"
# A smaller (8-bit) copy of OpenAI's CLIP ViT-B/32 that runs without PyTorch.
SOURCE = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/"
FILES = {"model.onnx": "onnx/model_quantized.onnx", "tokenizer.json": "tokenizer.json"}
# Fingerprints of the files we tested, so a broken or changed download is never used.
SHA256 = {"model.onnx": "0898a3facfdb27f0a041e57649b4989cfd094e4a0040d6ae75ed69917dfc7328",
          "tokenizer.json": "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd"}
END_TOKEN = 49407  # CLIP's "end of text" number


def download():
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name, remote in FILES.items():
        if not (FOLDER / name).exists():
            print("Downloading", remote)
            part = FOLDER / (name + ".part")
            urllib.request.urlretrieve(SOURCE + remote, part)
            with part.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != SHA256[name]:
                    part.unlink()
                    raise OSError(f"{name} did not download correctly")
            part.replace(FOLDER / name)  # only a finished file gets the real name


def is_ready():
    return all((FOLDER / name).exists() for name in FILES)


def load():
    download()  # does nothing if the files are already here
    import onnxruntime
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(FOLDER / "tokenizer.json")).compile()
    return onnxruntime.InferenceSession(str(FOLDER / "model.onnx")), tokenizer


def prepare(image):
    """Make the photo 224x224 and scale colours the way CLIP expects."""
    image = ImageOps.exif_transpose(image).convert("RGB")  # fix sideways phone photos
    image = ImageOps.fit(image, (224, 224), Image.Resampling.BICUBIC)
    x = np.asarray(image, dtype=np.float32) / 255
    x = (x - [0.48145466, 0.4578275, 0.40821073]) / [0.26862954, 0.26130258, 0.27577711]
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def classify(clip, image, items):
    """Return (item name, confidence) pairs, best first."""
    session, tokenizer = clip
    names = list(items)
    tokens = [tokenizer.encode(f"a photo of {items[n]['photo']}").ids for n in names]
    # Fill shorter sentences to equal length. The mask tells CLIP to skip the filling.
    longest = max(map(len, tokens))
    ids = [t + [END_TOKEN] * (longest - len(t)) for t in tokens]
    mask = [[1] * len(t) + [0] * (longest - len(t)) for t in tokens]
    scores = session.run(["logits_per_image"], {
        "pixel_values": prepare(image),
        "input_ids": np.array(ids, dtype=np.int64),
        "attention_mask": np.array(mask, dtype=np.int64),
    })[0][0]
    # Softmax: turn the scores into confidences that add up to 1.
    p = np.exp(scores - scores.max())
    p /= p.sum()
    return sorted(zip(names, p.tolist()), key=lambda pair: -pair[1])


def choose(ranked, named, min_confidence):
    """Pick the item from the photo's guesses, using the note to settle close calls.

    named: items the note mentions. Returns (item or None if unsure, confidence).
    """
    for name, confidence in ranked[:3]:
        if name in named and confidence >= 0.05:
            return name, confidence
    name, confidence = ranked[0]
    return (name if confidence >= min_confidence else None), confidence


def damage_score(clip, image, item):
    """How damaged the item looks, from 0 to 1. Compares "damaged X" with "new X", and so on."""
    scores = []
    for bad, good in [("damaged", "new "), ("broken", "")]:
        labels = {"bad": {"photo": f"{bad} {item['photo']}"}, "good": {"photo": f"{good}{item['photo']}"}}
        scores.append(dict(classify(clip, image, labels))["bad"])
    return sum(scores) / len(scores)


if __name__ == "__main__":
    download()
    print("CLIP is ready.")
