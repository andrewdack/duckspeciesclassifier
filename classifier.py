import torch
import torch.nn as nn
import torch.optim as optim
import os
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.models import EfficientNet_B0_Weights

from PIL import Image

class DuckClassifier:
    def __init__(self, species: list[str], checkpoint_path: str | None):
        self.species = species
        self.train_transform, self.inference_transform = self._get_transforms()
    
        self.model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)

        # freeze the pretrained layers of the efficient net model so that we are only training for the duck stuff
        for param in self.model.parameters():
            param.requires_grad = False
        
        # instead of last layer being like 1000 classes just make it 3, mallard, wood duck, mandarin duck
        self.model.classifier[-1] = nn.Linear(1280, len(species))

        if checkpoint_path and os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location = "cpu")
            self.model.load_state_dict(checkpoint["model_state"])

        self.model.eval()

    def predict(self, image: Image.Image, top_k: int = 5) -> list[dict]:
        tensor = self.inference_transform(image).unsqueeze(0)

        # cuz not training
        with torch.no_grad():
            logits = self.model(tensor)

        probs = torch.softmax(logits, dim=1)  # [1, num_species], all values sum to 1

        top_probs, top_indices = torch.topk(probs, k=min(top_k, len(self.species)), dim=1)

        top_probs   = top_probs.squeeze(0).tolist()    # [0.91, 0.06, 0.02, ...]
        top_indices = top_indices.squeeze(0).tolist()  # [2, 0, 1, ...]

        results = []
        for i, p in zip(top_indices, top_probs):
            results.append({"species": self.species[i], "probability": round(p, 4)})
        return results

    def train(self, data_directory: str, epochs: int, learning_rate: float, save_path: str | None = None):
        train_dataset = ImageFolder(root=f"{data_directory}/train", transform=self.train_transform)
        val_dataset = ImageFolder(root=f"{data_directory}/val", transform=self.inference_transform)

        # batch 32 iamges at once and shuffle to prevent from learning the order of the images
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

        # need to set up the loss function now
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr = learning_rate
        )

        for epoch in range(epochs):
            #reset the running loss on each epoch
            self.model.train()
            running_loss = 0
            for images, labels in train_loader:
                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                #back propagation
                loss.backward()
                optimizer.step()

                running_loss += loss.item()

            avg_loss = running_loss / len(train_loader)
            print(F"Epoch {epoch + 1} out of {epochs} | Loss: {avg_loss:.4f}")

            self.model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for images, labels, in val_loader:
                    outputs = self.model(images)
                    _, predicted = torch.max(outputs, dim=1)
                    correct += (predicted == labels).sum().item()
                    total += labels.size(0)
            accuracy = correct / total
            print(f"Evaluation accuracy: {accuracy:.2%}")

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save({
                "model_state": self.model.state_dict(),
                "species": self.species
            }, save_path)
            print(f"Saved checkpoint → {save_path}")

        self.model.eval()  # back to inference mode when done

    def _get_transforms(self):
        imagenet_mean = [0.485, 0.456, 0.406]  # precomputed across ImageNet
        imagenet_std  = [0.229, 0.224, 0.225]

        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(224),   # random zoom + crop
            transforms.RandomHorizontalFlip(),   # mirror the duck
            transforms.ColorJitter(             # vary brightness/contrast/color
                brightness=0.2,
                contrast=0.2,
                saturation=0.2
            ),
            transforms.ToTensor(),               # PIL → [0,1] float tensor
            transforms.Normalize(imagenet_mean, imagenet_std)
        ])

        inference_transform = transforms.Compose([
            transforms.Resize(256),              # slightly larger than 224
            transforms.CenterCrop(224),          # then crop the center
            transforms.ToTensor(),
            transforms.Normalize(imagenet_mean, imagenet_std)
        ])

        return train_transform, inference_transform