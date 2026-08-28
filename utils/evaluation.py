import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import classification_report, confusion_matrix
from typing import Tuple, Dict, Union
from torch.utils.data import DataLoader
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
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    # 1. Identificar las clases presentes en el conjunto de datos
    present_labels = np.unique(np.concatenate((all_labels, all_preds)))

    # 2. Mapeo inverso ajustado a las clases presentes
    inverse_label_map = {v: k for k, v in label_map.items()}
    target_names = [str(inverse_label_map[i]) for i in present_labels]

    # 3. Classification Report
    report_dict = classification_report(
            all_labels, 
            all_preds, 
            labels = present_labels,
            target_names = target_names, 
            output_dict = True)
    report_df = pd.DataFrame(report_dict).transpose()
    report_df.to_csv(os.path.join(save_dir, f"{prefix}_classification_report.csv"))

    # 4. Matriz de Confusion
    cm = confusion_matrix(all_labels, all_preds, labels = present_labels)

    # 5. Ajuste dinámico de la figura según la cantidad de clases reales
    fig_size = max(10, len(present_labels) * 0.35)
    plt.figure(figsize = (fig_size, fig_size * 0.85))

    # 6. Máscara para ocultar celdas en cero
    mask = cm == 0

    sns.heatmap(
            cm, 
            annot = True, 
            fmt = "d", 
            cmap = "Blues", 
            mask = mask,
            xticklabels = target_names, 
            yticklabels = target_names,
            annot_kws = {"size": 8},
            cbar_kws = {"shrink": 0.8})

    plt.title(f'Matriz de Confusión - {prefix}', pad = 20)
    plt.ylabel('Etiqueta Verdadera')
    plt.xlabel('Predicción')
    plt.xticks(rotation = 45, ha = "right", fontsize = 9)
    plt.yticks(fontsize = 9)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{prefix}_confusion_matrix.png"), dpi = 300, bbox_inches = 'tight')
    plt.close()
        
    return report_dict["accuracy"], report_dict["macro avg"]["f1-score"]
