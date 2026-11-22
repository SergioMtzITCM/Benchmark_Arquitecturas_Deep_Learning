#!/usr/bin/env python3
"""reevaluate_checkpoints.py -- re-evalua (solo inferencia) los best_model.pth ya guardados con evaluate_and_report PARCHEADO.

*** NO PROBADO en el entorno de redaccion (no habia torch). Replica literalmente las construcciones de main_benchmark.py. ***
Ejecutar desde la raiz del repositorio (donde estan models/, utils/, configs/) y despues de aplicar evaluation_patch.md.

Uso:  python reevaluate_checkpoints.py --arch ViT --root ./ViT_Benchmark_Results
      (--arch in {ViT, MicroViT, MobileNetV2, ResNet-18}; repetir por arquitectura)

Importante: el modelo reconstruido DEBE ser el mismo con el que se entreno (misma clase ViT/MicroViT/...); si el codigo del
modelo cambio despues del entrenamiento (p. ej. se corrigio el ViT), load_state_dict(strict=True) fallara o, peor, las metricas
no reproduciran las del articulo. Se compara la exactitud y el F1 macro re-evaluados con los guardados en *_classification_report.csv.
"""
import argparse
import os

import pandas as pd
import torch

from configs.config import BaseConfig, MicroViTConfig, MobileNetConfig, ResNetConfig
from models.microvit_core import MicroViTModel
from models.mobilenet_core import MobileNetModel
from models.resnet_core import ResNetModel
from models.vit_core import ViTModel
from utils.data import get_in_distribution_dataset, get_out_distribution_dataset
from utils.evaluation import evaluate_and_report

FRACS = [1.0, 0.5, 0.25, 0.10, 0.05]
SEEDS = [42, 183, 320, 543, 999]
BATCH_SIZE, NUM_WORKERS, PREFETCH = 192, 8, 3


def build(arch, num_classes):
    if arch == "ViT":
        return ViTModel(BaseConfig(hidden_size=192, num_hidden_layers=12, num_attention_heads=3, intermediate_size=768,
                                   hidden_dropout_prob=0.1, attention_probs_dropout_prob=0.1, image_size=224,
                                   patch_size=16, num_channels=3, num_classes=num_classes))
    if arch == "MicroViT":
        return MicroViTModel(MicroViTConfig(model="S3", image_size=224, num_channels=3, num_classes=num_classes))
    if arch == "MobileNetV2":
        return MobileNetModel(MobileNetConfig(model="V2", image_size=224, num_channels=3, num_classes=num_classes))
    if arch == "ResNet-18":
        return ResNetModel(ResNetConfig(image_size=224, num_channels=3, num_classes=num_classes))
    raise SystemExit(f"arquitectura desconocida: {arch}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--idd_h5", default="./In_Distribution_Dataset/IDD.h5")
    ap.add_argument("--idd_csv", default="./In_Distribution_Dataset/IDD_labels.csv")
    ap.add_argument("--ood_h5", default="./Out_Distribution_Dataset/ODD.h5")
    ap.add_argument("--ood_csv", default="./Out_Distribution_Dataset/ODD_labels.csv")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for f in FRACS:
        for s in SEEDS:
            run_dir = os.path.join(a.root, f"Frac_{f}", f"Seed_{s}")
            ckpt = os.path.join(run_dir, "checkpoints", "best_model.pth")
            if not os.path.exists(ckpt):
                print(f"[FALTA] {ckpt}")
                continue
            # El test IDD depende solo de (semilla); se pasa train_fraction=f para obtener tambien el label_map correcto.
            _, _, test_loader, label_map = get_in_distribution_dataset(
                h5_path=a.idd_h5, csv_path=a.idd_csv, train_fraction=f, batch_size=BATCH_SIZE, seed=s,
                num_workers=NUM_WORKERS, prefetch_factor=PREFETCH)
            ood_loader = get_out_distribution_dataset(h5_path=a.ood_h5, csv_path=a.ood_csv, label_map=label_map,
                                                      batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, prefetch_factor=PREFETCH)
            model = build(a.arch, len(label_map)).to(device)
            raw = torch.load(ckpt, map_location=device, weights_only=False)["model_state_dict"]
            model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in raw.items()}, strict=True)
            for prefix, loader in (("IDD", test_loader), ("ODD", ood_loader)):
                old = pd.read_csv(os.path.join(run_dir, f"{prefix}_classification_report.csv"), index_col=0)
                acc, f1 = evaluate_and_report(model, loader, label_map, device, run_dir, prefix)
                f1_old = float(old.loc["macro avg", "f1-score"])
                flag = "OK" if abs(f1 - f1_old) < 1e-6 else "DIFIERE"
                print(f"{a.arch} frac={f} seed={s} {prefix}: acc={acc:.4f} f1={f1:.4f} (guardado f1={f1_old:.4f}) [{flag}]")


if __name__ == "__main__":
    main()
