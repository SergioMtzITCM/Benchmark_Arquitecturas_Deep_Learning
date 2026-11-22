#!/usr/bin/env python3
"""count_params.py -- parametros entrenables de las cuatro configuraciones (rellena 'Parametros entrenables (M)' de las Tablas 5 y 6).

*** NO PROBADO en el entorno de redaccion (no habia torch). Replica las configuraciones de main_benchmark.py. ***
Ejecutar desde la raiz del repositorio. Opcional: FLOPs con fvcore/thop si estan instalados (aqui solo se cuentan parametros).
"""
from configs.config import BaseConfig, MicroViTConfig, MobileNetConfig, ResNetConfig
from models.microvit_core import MicroViTModel
from models.mobilenet_core import MobileNetModel
from models.resnet_core import ResNetModel
from models.vit_core import ViTModel

NUM_CLASSES = 31
models = {
    "ViT (personalizado)": ViTModel(BaseConfig(hidden_size=192, num_hidden_layers=12, num_attention_heads=3, intermediate_size=768,
                                               hidden_dropout_prob=0.1, attention_probs_dropout_prob=0.1, image_size=224,
                                               patch_size=16, num_channels=3, num_classes=NUM_CLASSES)),
    "MicroViT-S3": MicroViTModel(MicroViTConfig(model="S3", image_size=224, num_channels=3, num_classes=NUM_CLASSES)),
    "MobileNetV2": MobileNetModel(MobileNetConfig(model="V2", image_size=224, num_channels=3, num_classes=NUM_CLASSES)),
    "ResNet-18": ResNetModel(ResNetConfig(image_size=224, num_channels=3, num_classes=NUM_CLASSES)),
}
for name, m in models.items():
    tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
    tot = sum(p.numel() for p in m.parameters())
    print(f"{name}: entrenables = {tr:,} ({tr / 1e6:.2f} M) | totales = {tot:,}")
