# %%
# 0

import torch
import torchvision
from src.helper_functions import set_seeds
from src.model import create_effnetb2_model


effnetb2_food101, effnetb2_transforms = create_effnetb2_model(num_classes=101)

# %%
# 1

from torchinfo import summary

summary(
    effnetb2_food101,
    input_size=(1, 3, 224, 224),
    col_names=["input_size", "output_size", "num_params", "trainable"],
    col_width=20,
    row_settings=["var_names"],
)

# %%
# 1

food_101_train_transforms = torchvision.transforms.Compose(
    [torchvision.transforms.TrivialAugmentWide(), effnetb2_transforms]
)


# %%
# 1

from torchvision import datasets

from pathlib import Path

data_dir = Path("data")

train_data = datasets.Food101(
    root=data_dir, split="train", transform=food_101_train_transforms, download=True
)

test_data = datasets.Food101(
    root=data_dir, split="test", transform=effnetb2_transforms, download=True
)

# %%
# 1

food101_class_names = train_data.classes

from torch.utils.data import random_split


def split_dataset(
    dataset: torch.utils.data.Dataset,
    split_size: float = 0.2,
    seed: int | None = 42,
):
    length_1 = int(len(dataset) * split_size)
    length_2 = len(dataset) - length_1

    print(f"[INFO] Splitting dataset into lengths: {length_1} and {length_2}")
    random_split_1, random_split_2 = torch.utils.data.random_split(
        dataset=dataset, lengths=[length_1, length_2], generator=torch.manual_seed(seed)
    )

    return random_split_1, random_split_2


train_data_food101_20_percent, _ = split_dataset(train_data, split_size=0.2)
test_data_food101_20_percent, _ = split_dataset(test_data, split_size=0.2)

# %%
# 1

import os

os.cpu_count()

# %%
# 1
NUM_WORKERS = 4
BATCH_SIZE = 32

train_dataloader_food101_20_percent = torch.utils.data.DataLoader(
    dataset=train_data_food101_20_percent,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
)

test_dataloader_food101_20_percent = torch.utils.data.DataLoader(
    dataset=test_data_food101_20_percent,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
)

# %%
# 1
device = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 5

from src import engine

optimiser = torch.optim.Adam(params=effnetb2_food101.parameters(), lr=0.001)

loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

set_seeds()

effnet_food101_results = engine.train(
    model=effnetb2_food101,
    train_dataloader=train_dataloader_food101_20_percent,
    test_dataloader=test_dataloader_food101_20_percent,
    optimiser=optimiser,
    loss_fn=loss_fn,
    epochs=EPOCHS,
    class_names=food101_class_names,
    device=device,
)

# %%
# 1

from src.helper_functions import plot_loss_curves

plot_loss_curves(effnet_food101_results)

# %%
# 1

from src.utils import save_model

effnetb2_food101_model_path = "effnetb2_food101_20_percent.pth"

save_model(
    model=effnetb2_food101,
    target_dir="models",
    model_name=effnetb2_food101_model_path,
)

# %%
# 1

foodvision_big_demo_path = Path("/home/ming/work/foodvision_big_demo")
foodvision_big_classnames_path = foodvision_big_demo_path / "src" / "classnames.txt"
with open(foodvision_big_classnames_path, "w") as f:
    print(f"[INFO] Saving class names to: {foodvision_big_classnames_path}")
    f.write("\n".join(food101_class_names))

# %%
# 1

with open(foodvision_big_classnames_path, "r") as f:
    foodvision_big_classnames_loaded = [line.strip() for line in f.readlines()]

foodvision_big_classnames_loaded[:5]


# %%
# 1
from shutil import copy
from pathlib import Path

data_dir = Path("data/food-101/images")
examples_dir = Path("examples")
examples_dir.mkdir(exist_ok=True)
for class_folder in data_dir.iterdir():
    if class_folder.is_dir():
        images = list(class_folder.glob("*.jpg"))
        if images:
            example_entry = images[0]
            new_name = class_folder.name + example_entry.suffix
            copy(example_entry, examples_dir / new_name)
