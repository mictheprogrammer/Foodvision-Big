from src.predict import predict
from src.model import create_effnetb2_model
import gradio as gr
import torch
from pathlib import Path
from shutil import copy
import os

model, model_transforms = create_effnetb2_model(num_classes=101)
model.load_state_dict(
    torch.load(
        f="models/effnetb2_food101_20_percent.pth",
        map_location=torch.device("cpu"),
    )
)

with open("src/class_names.txt", "r") as f:
    class_names = [line.strip() for line in f.readlines()]


def pred_fn(img):
    return predict(model, img, model_transforms, class_names=class_names)


example_list = [["examples/" + example] for example in os.listdir("examples")]


title = "Foodvision Mini"
description = "An EfficentnetB2 feature extractor model trained on 101 classes of food from the Food101 dataset"
article = "A bigger version of Foodvision Mini"

demo = gr.Interface(
    fn=pred_fn,
    inputs=gr.Image(type="pil"),
    outputs=[
        gr.Label(num_top_classes=3, label="Predictions"),
        gr.Number(label="Prediction Time (seconds)"),
    ],
    title=title,
    description=description,
    article=article,
    examples=example_list,
)

demo.launch()
