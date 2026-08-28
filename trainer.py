import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
from typing import Optional, Union
from sklearn.metrics import accuracy_score, f1_score

from torch.cuda.amp import autocast, GradScaler

from models.vit_core import ViTModel
from models.microvit_core import MicroViTModel
from models.mobilenet_core import MobileNetModel
from models.resnet_core import ResNetModel


class ClassificationTrainer:
    def __init__(self,
                 model: Union[ViTModel, MicroViTModel, MobileNetModel, ResNetModel],
                 train_dataloader: DataLoader,
                 val_dataloader: DataLoader,
                 optimizer: optim.Optimizer,
                 lr_scheduler: LRScheduler,
                 device: torch.device,
                 epochs: int,
                 save_dir: str = "outputs") -> None:

        self.model = model.to(device)
        self.train_loader = train_dataloader
        self.val_loader = val_dataloader
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.device = device
        self.epochs = epochs

        self.criterion = nn.CrossEntropyLoss()

        # AMP
        self.scaler = torch.amp.GradScaler(device = device)

        # Metrics Traking
        self.history = {
            "train_loss": [], "val_loss": [],
            "train_acc": [], "train_f1": [],
            "val_acc": [], "val_f1": []
        }

        self.best_metric = 0.0

        # Directories
        self.checkpoint_dir = os.path.join(save_dir, "checkpoints")
        self.figures_dir = os.path.join(save_dir, "figures")

        for d in [self.checkpoint_dir, self.figures_dir]:
            os.makedirs(d, exist_ok = True)

    def train(self) -> None:
        print(f"Iniciando Entrenamiento en {self.device} por {self.epochs} épocas...")

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            epoch_loss = 0.0
            all_preds = []
            all_labels = []
            
            pbar = tqdm(self.train_loader, desc = f"Época {epoch}/{self.epochs} [Train]", unit = "batch", leave = True)

            for images, labels in pbar:

                images, labels = images.to(self.device), labels.to(self.device)
                self.optimizer.zero_grad()

                # Forward Pass (AMP)
                with torch.autocast(device_type = self.device.type):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)

                # Scale, Backward Pass and Optimization - AMP
                self.scaler.scale(loss).backward()

                # Gradient Clipping
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm = 1.0)

                # Optimizer step using the scaler
                self.scaler.step(self.optimizer)
                self.scaler.update()

                # Update Metrics
                epoch_loss += loss.item()
                
                preds = torch.argmax(outputs, dim = 1)
                all_preds.extend(preds.view(-1).detach().cpu().numpy().tolist())
                all_labels.extend(labels.view(-1).detach().cpu().numpy().tolist())

                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    current_acc = accuracy_score(all_labels, all_preds)
                    current_f1 = f1_score(all_labels, all_preds, average = "macro")

                # Update Postfix with Loss, Acc y F1
                pbar.set_postfix({
                    "Loss": f"{loss.item():.4f}",
                    "Acc": f"{current_acc:.4f}",
                    "F1": f"{current_f1:.4f}"
                })


            # Update the Scheduler
            self.lr_scheduler.step()

            # Compute Train Metrics
            train_acc = accuracy_score(all_labels, all_preds)
            train_f1 = f1_score(all_labels, all_preds, average = "macro")
            avg_train_loss = epoch_loss / len(self.train_loader)

            # Validation Phase
            val_loss, val_acc, val_f1 = self._validate(epoch)

            # Record and Checkpointing
            self.history["train_loss"].append(avg_train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["train_acc"].append(train_acc)
            self.history["train_f1"].append(train_f1)
            self.history["val_acc"].append(val_acc)
            self.history["val_f1"].append(val_f1)

            is_best = val_f1 > self.best_metric
            if is_best:
                self.best_metric = val_f1

            # Save Checkpoints
            self._save_checkpoint(epoch, val_loss, val_f1, is_best)
            
            
        # Plot Metrics
        self._plot_metrics()

        print("Entrenamiento Completado...")

    @torch.no_grad()
    def _validate(self, epoch: int) -> tuple[float, float, float]:
        self.model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []

        pbar = tqdm(self.val_loader, desc=f"Época {epoch}/{self.epochs} [Val]", unit = "batch", leave = True)

        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)
            with torch.autocast(device_type = self.device.type):
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

            val_loss += loss.item()
            preds = torch.argmax(outputs, dim = 1)
            all_preds.extend(preds.view(-1).detach().cpu().numpy().tolist())
            all_labels.extend(labels.view(-1).detach().cpu().numpy().tolist())

            current_loss = val_loss / (pbar.n + 1)
            current_acc = accuracy_score(all_labels, all_preds)
            current_f1 = f1_score(
                all_labels,
                all_preds,
                average = "macro"
            )
    
            pbar.set_postfix({
                "Loss": f"{current_loss:.4f}",
                "Acc": f"{current_acc:.4f}",
                "F1": f"{current_f1:.4f}"
            })

        avg_loss = val_loss / len(self.val_loader)
        acc = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average = "macro")

        tqdm.write(
            f"Época {epoch}/{self.epochs} [Val] -> "
            f"Loss: {avg_loss:.4f} | "
            f"Acc: {acc:.4f} | "
            f"F1: {f1:.4f}"
        )

        return avg_loss, acc, f1


    def _save_checkpoint(self,
                         epoch: int,
                         loss: float,
                         f1: float,
                         is_best: bool) -> None:
        """Saves a Model Checkpoint"""

        # Extract the pure model
        unwrapped_model = self.model._orig_mod if hasattr(self.model, "_orig_mod") else self.model

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": unwrapped_model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "lr_scheduler_state_dict": self.lr_scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "val_loss": loss,
            "val_f1": f1,
            "config": unwrapped_model.config.__dict__ if hasattr(unwrapped_model, "config") else None
        }

        # Save Latest
        last_path = os.path.join(self.checkpoint_dir, "latest_checkpoint.pth")
        torch.save(checkpoint, last_path)

        # Saves if is the best
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, "best_model.pth")
            torch.save(checkpoint, best_path)
            print(f"-> Nuevo Mejor Modelo Guardado")

    def _plot_metrics(self) -> None:
        epochs_range = range(1, self.epochs + 1)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize = (16, 6))

        # Loss Plot
        ax1.plot(epochs_range, self.history["train_loss"], label = "Train Loss")
        ax1.plot(epochs_range, self.history["val_loss"], label = "Val Loss", linestyle = "--")
        ax1.set_title("Evolución de la Pérdida")
        ax1.set_xlabel("Épocas")
        ax1.set_ylabel("CrossEntropy")
        ax1.legend()
        ax1.grid(True, alpha = 0.3)

        # Acc & F1 Plot
        ax2.plot(epochs_range, self.history["train_acc"], label = "Train Acc")
        ax2.plot(epochs_range, self.history["val_acc"], label = "Val Acc", linestyle = "--")
        ax2.plot(epochs_range, self.history["val_f1"], label = "Val F1 (Macro)", linestyle = ":")
        ax2.set_title("Evolución de Métricas")
        ax2.set_xlabel("Épocas")
        ax2.set_ylabel("Score")
        ax2.legend()
        ax2.grid(True, alpha = 0.3)

        plt.savefig(os.path.join(self.figures_dir, "training_metrics.png"), dpi = 300)
        plt.close(fig)



        
