
import os
import sys

os.environ.setdefault("KAGGLEHUB_CACHE", os.path.abspath("kagglehub_cache"))

import cv2
import kagglehub
import numpy as np
import pandas as pd
import torch
from torchvision import models

CLASSES = ["glioma", "meningioma", "pituitary"]


def preprocess(img):
    """Same steps as the notebook: crop the brain, resize, denoise, CLAHE, normalize."""
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
        if w > 20 and h > 20:
            img = img[y:y + h, x:x + w]
    img = cv2.resize(img, (288, 288), interpolation=cv2.INTER_AREA)
    img = cv2.medianBlur(img, 3)
    img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)


def load_models():
    effnet = models.efficientnet_b3()
    effnet.classifier[1] = torch.nn.Linear(1536, 3)
    densenet = models.densenet121()
    densenet.classifier = torch.nn.Linear(1024, 3)
    regnet = models.regnet_y_3_2gf()
    regnet.fc = torch.nn.Linear(1512, 3)

    nets = {"EfficientNet-B3": effnet, "DenseNet121": densenet, "RegNetY-3.2GF": regnet}
    for name, net in nets.items():
        net.load_state_dict(torch.load(f"outputs/models/{name}.pth", map_location="cpu"))
        net.eval()
    return list(nets.values())


def predict(path, nets):
    """Return the 3 class probabilities, averaged over the 3 CNNs."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        sys.exit(f"Could not read image: {path}")
    x = torch.tensor(preprocess(img)).float() / 255
    x = x.repeat(3, 1, 1)
    x = (x - torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    batch = torch.stack([x, x.flip(2)])  # the image and its mirror image
    with torch.no_grad():
        return torch.stack([net(batch).softmax(1).mean(0) for net in nets]).mean(0).numpy()


def show(path, nets, true_label=None):
    probs = predict(path, nets)
    print("\nImage:     ", os.path.basename(path))
    if true_label:
        print("True class:", true_label)
    print("Prediction:", CLASSES[probs.argmax()])
    for name, p in zip(CLASSES, probs):
        print(f"   {name:<11} {p:.1%}")


if __name__ == "__main__":
    nets = load_models()
    if len(sys.argv) > 1:
        show(sys.argv[1], nets)
    else:
        data = kagglehub.dataset_download("masoudnickparvar/brain-tumor-mri-dataset/versions/2")
        split = pd.read_csv("outputs/results/data_split.csv")
        test = split[split["split"] == "test"]
        for name in CLASSES:
            row = test[test["label"] == name].sample(1).iloc[0]
            show(os.path.join(data, row["path"]), nets, name)
