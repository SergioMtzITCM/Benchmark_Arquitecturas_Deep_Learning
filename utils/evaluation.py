import os
from sklearn.utils.extmath import device
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import classification_report, confusion_matrix
from typing import Tuple, Dict, Union
from torch.utils.data import DataLoader, dataloader

from models.vit_core import ViTModel
from models.microvit_core import MicroViTModel
from models.mobilenet_core import MobileNetModel


@torch.no_grad()
def evaluate_and_report(model: Union[ViTModel, MicroViTModel, MobileNetModel],
                        dataloader: DataLoader,
                        label_map: Dict[str, int],
                        device: torch.device,
                        save_dir: str,
                        prefix: str) -> Tuple[float, float]:

    """
    Evalúa el modelo y genera reportes detallados y matrices de confusión.
    prefix: ejemplo. 'IID_Test' o 'ODD_Test'
    """

    model.eval()
    all_preds = []
    all_labels = []

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        preds = torch.argmax(outputs, dim = 1)
        all_preds.extend(preds.view(-1).detach().cpu().numpy().tolist())
        all_labels.extend(labels.view(-1).detach().cpu().numpy().tolist())

    # Mapeo Inverso: de índice [0, C-1] a la etiqueta original
    inverse_label_map = {v: k for k, v in label_map.items()}
    num_classes = len(label_map)
    target_names = [str(inverse_label_map[i]) for i in range(num_classes)]

    # 1. Classification Report
    report_dict = classification_report(all_labels, all_preds, target_names = target_names)
    report_df = pd.DataFrame(report_dict).transpose()
    report_df.to_csv(os.path.join(save_dir, f"{prefix}_classification_report.csv"))

    # 2. Matriz de Confusion
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize = (10, 8))
    sns.heatmap(cm, annot = True, fmt = "d", cmap = "Blues", xticklabels = target_names, yticklabels = target_names)

    plt.title(f'Matriz de Confusión - {prefix}')
    plt.ylabel('Etiqueta Verdadera')
    plt.xlabel('Predicción')
    plt.xticks(rotation = 45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{prefix}_confusion_matrix.png"), dpi = 300)
    plt.close()
        
    return report_dict["accuracy"], report_dict["macro avg"]["f1-score"]
