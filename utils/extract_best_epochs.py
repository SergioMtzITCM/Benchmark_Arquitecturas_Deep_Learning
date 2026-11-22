#!/usr/bin/env python3
"""extract_best_epochs.py -- extrae, de los checkpoints ya guardados, la epoca seleccionada de cada corrida y los parametros reales del scheduler.

*** NO PROBADO en el entorno de redaccion (no habia torch). Requiere torch (solo para leer los .pth; no usa GPU). ***

trainer.py guarda, en <run>/checkpoints/best_model.pth y latest_checkpoint.pth, un diccionario con 'epoch', 'val_f1' y
'lr_scheduler_state_dict'. Por tanto NO hace falta reentrenar ni re-evaluar:
  * epoca_seleccionada = best_model.pth['epoch'], val_f1_seleccionado = best_model.pth['val_f1']
  * del state_dict del SequentialLR de latest_checkpoint.pth se leen los valores REALES con que se entreno:
        milestones, LinearLR.total_iters (= WARMUP_EPOCHS), start_factor, CosineAnnealingLR.T_max y eta_min,
        y la tasa de aprendizaje final (_last_lr) tras la epoca 30.
  Eso permite confirmar el calendario efectivo (milestone = 5 y el calentamiento configurado de cada familia) y la tasa final.

Uso:
   python extract_best_epochs.py --roots ResNet-18=./ResNet_Benchmark_Results MobileNetV2=./MobileNet_Benchmark_Results \
          MicroViT=./MicroViT_Benchmark_Results ViT=./ViT_Benchmark_Results --out ./analisis
Salidas: epocas_seleccionadas.csv (una fila por corrida), epocas_seleccionadas_resumen.csv (mediana, min, max por arquitectura x fraccion)
         y scheduler_real.csv (parametros del scheduler por arquitectura; avisa si difieren entre corridas).
Las curvas de aprendizaje de cada corrida ya existen como <run>/figures/training_metrics.png (trainer.py las grafica).
"""
import argparse
import os

import pandas as pd

FRACS = [1.0, 0.5, 0.25, 0.10, 0.05]
SEEDS = [42, 183, 320, 543, 999]


def load(path):
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # versiones antiguas de torch sin el argumento
        return torch.load(path, map_location="cpu")


def sched_params(sd):
    """Extrae parametros del state_dict de SequentialLR (si es otro tipo de scheduler, devuelve lo que haya)."""
    out = {"tipo": "SequentialLR" if "_schedulers" in sd else "otro", "milestones": sd.get("_milestones"),
           "last_epoch": sd.get("last_epoch"), "lr_final": (sd.get("_last_lr") or [None])[0]}
    for s in sd.get("_schedulers", []) or []:
        if "total_iters" in s:
            out.update(warmup_total_iters=s["total_iters"], start_factor=s.get("start_factor"), end_factor=s.get("end_factor"))
        if "T_max" in s:
            out.update(T_max=s["T_max"], eta_min=s.get("eta_min"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="+", required=True, help="NOMBRE=ruta (como en aggregate_results.py)")
    ap.add_argument("--out", default="./analisis")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows, sch = [], []
    for it in a.roots:
        name, root = it.split("=", 1)
        for f in FRACS:
            for s in SEEDS:
                run = os.path.join(root, f"Frac_{f}", f"Seed_{s}", "checkpoints")
                best, last = os.path.join(run, "best_model.pth"), os.path.join(run, "latest_checkpoint.pth")
                if not os.path.exists(best):
                    print("[FALTA]", best)
                    continue
                b = load(best)
                row = dict(arquitectura=name, fraccion=f, semilla=s, epoca_seleccionada=b.get("epoch"), val_f1_seleccionado=b.get("val_f1"))
                if os.path.exists(last):
                    l = load(last)
                    row["epoca_ultima"] = l.get("epoch")
                    p = sched_params(l.get("lr_scheduler_state_dict", {}))
                    sch.append(dict(arquitectura=name, fraccion=f, semilla=s, **p))
                rows.append(row)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(a.out, "epocas_seleccionadas.csv"), index=False)
    if len(R):
        S = R.groupby(["arquitectura", "fraccion"]).epoca_seleccionada.agg(mediana="median", minimo="min", maximo="max").reset_index()
        S.to_csv(os.path.join(a.out, "epocas_seleccionadas_resumen.csv"), index=False)
        print(S.to_string(index=False))
        print("\nCorridas en que el punto de control es la ultima epoca (el modelo seguia mejorando al terminar):")
        print(R[R.epoca_seleccionada == R.get("epoca_ultima", 30)].groupby(["arquitectura", "fraccion"]).size().to_string())
    if sch:
        P = pd.DataFrame(sch)
        P.to_csv(os.path.join(a.out, "scheduler_real.csv"), index=False)
        cols = [c for c in ("milestones", "warmup_total_iters", "start_factor", "T_max", "eta_min") if c in P]
        P["milestones"] = P["milestones"].astype(str)
        print("\nParametros REALES del scheduler por arquitectura (si hay mas de una fila por arquitectura, difieren entre corridas):")
        print(P.groupby("arquitectura")[cols].agg(lambda v: sorted(set(map(str, v)))).to_string())
        print("\nTasa final tras la epoca 30 (min / max por arquitectura):")
        print(P.groupby("arquitectura").lr_final.agg(["min", "max"]).to_string())


if __name__ == "__main__":
    main()
