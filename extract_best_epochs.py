"""extract_best_epochs.py (v2) -- extrae, de los checkpoints ya guardados, la epoca seleccionada de cada corrida y los
parametros REALES del optimizador y del scheduler con que se entreno. No reentrena ni usa GPU; solo necesita torch para leer los .pth.

trainer.py guarda, en <run>/checkpoints/best_model.pth y latest_checkpoint.pth, un diccionario con 'epoch', 'val_f1',
'optimizer_state_dict' y 'lr_scheduler_state_dict'. Por tanto:
  * epoca_seleccionada = best_model.pth['epoch'], val_f1_seleccionado = best_model.pth['val_f1']
  * del state_dict del SequentialLR de latest_checkpoint.pth se leen: milestones, LinearLR.total_iters (= WARMUP_EPOCHS),
    start_factor, CosineAnnealingLR.T_max y eta_min, y base_lrs de cada sub-scheduler (= tasa base con que se construyo el calendario).
  * NUEVO (v2): del optimizer_state_dict de latest_checkpoint.pth se leen, por grupo de parametros, initial_lr (tasa base),
    betas, weight_decay, eps y amsgrad. Con ello se comprueban los comentarios de main_benchmark.py (tasa base, decaimiento de pesos y beta_2).

NOTA sobre 'lr_tras_ultimo_paso' (antes 'lr_final'): es _last_lr del scheduler, es decir, la tasa DESPUES de la llamada 30 a scheduler.step().
Esa tasa corresponderia a una epoca 31 que no se entrena. La tasa con la que se entreno la epoca 30 es la obtenida tras 29 llamadas
(la imprime verify_lr_schedule.py).

Uso:
   python extract_best_epochs.py --roots ResNet-18=./ResNet_Benchmark_Results MobileNetV2=./MobileNet_Benchmark_Results \
          MicroViT=./MicroViT_Benchmark_Results ViT=./ViT_Benchmark_Results --out ./analisis
Salidas: epocas_seleccionadas.csv (una fila por corrida), epocas_seleccionadas_resumen.csv (mediana, min, max),
         scheduler_real.csv (una fila por corrida) y optimizador_real.csv (una fila por corrida y grupo de parametros).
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
    """Parametros del state_dict de SequentialLR (si es otro tipo de scheduler, devuelve lo que haya)."""
    out = {"tipo": "SequentialLR" if "_schedulers" in sd else "otro", "milestones": sd.get("_milestones"),
           "last_epoch": sd.get("last_epoch"), "lr_tras_ultimo_paso": (sd.get("_last_lr") or [None])[0]}
    for s in sd.get("_schedulers", []) or []:
        if "total_iters" in s:
            out.update(warmup_total_iters=s["total_iters"], start_factor=s.get("start_factor"), end_factor=s.get("end_factor"),
                       base_lr_calentamiento=(s.get("base_lrs") or [None])[0])
        if "T_max" in s:
            out.update(T_max=s["T_max"], eta_min=s.get("eta_min"), base_lr_coseno=(s.get("base_lrs") or [None])[0])
    return out


def optim_params(od):
    """Una fila por grupo de parametros del optimizer_state_dict (lr = tasa actual, initial_lr = tasa base si el scheduler la guardo)."""
    rows = []
    for i, g in enumerate((od or {}).get("param_groups", [])):
        b = g.get("betas") or (None, None)
        rows.append(dict(grupo=i, lr_actual=g.get("lr"), initial_lr=g.get("initial_lr"), beta1=b[0], beta2=b[1],
                         weight_decay=g.get("weight_decay"), eps=g.get("eps"), amsgrad=g.get("amsgrad")))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="+", required=True, help="NOMBRE=ruta (como en aggregate_results.py)")
    ap.add_argument("--out", default="./analisis")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    rows, sch, opt = [], [], []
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
                    sch.append(dict(arquitectura=name, fraccion=f, semilla=s, **sched_params(l.get("lr_scheduler_state_dict", {}))))
                    for r in optim_params(l.get("optimizer_state_dict")):
                        opt.append(dict(arquitectura=name, fraccion=f, semilla=s, **r))
                rows.append(row)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(a.out, "epocas_seleccionadas.csv"), index=False)
    if len(R):
        S = R.groupby(["arquitectura", "fraccion"]).epoca_seleccionada.agg(mediana="median", minimo="min", maximo="max").reset_index()
        S.to_csv(os.path.join(a.out, "epocas_seleccionadas_resumen.csv"), index=False)
        print(S.to_string(index=False))
        print("\nCorridas en que el punto de control es la ultima epoca (el modelo seguia mejorando al terminar):")
        print(R[R.epoca_seleccionada == R.get("epoca_ultima", 30)].groupby(["arquitectura", "fraccion"]).size().to_string())
    pd.set_option("display.float_format", "{:.10g}".format)
    if sch:
        P = pd.DataFrame(sch)
        P.to_csv(os.path.join(a.out, "scheduler_real.csv"), index=False)
        P["milestones"] = P["milestones"].astype(str)
        cols = [c for c in ("milestones", "warmup_total_iters", "start_factor", "T_max", "eta_min", "base_lr_calentamiento", "base_lr_coseno") if c in P]
        print("\nParametros REALES del scheduler por arquitectura (si hay mas de un valor por celda, difieren entre corridas):")
        print(P.groupby("arquitectura")[cols].agg(lambda v: sorted(set(map(str, v)))).to_string())
        print("\nTasa tras la ultima llamada a scheduler.step() (min / max por arquitectura):")
        print(P.groupby("arquitectura").lr_tras_ultimo_paso.agg(["min", "max"]).to_string())
    if opt:
        O = pd.DataFrame(opt)
        O.to_csv(os.path.join(a.out, "optimizador_real.csv"), index=False)
        oc = [c for c in ("initial_lr", "beta1", "beta2", "weight_decay", "eps", "amsgrad") if c in O]
        print("\nParametros REALES del optimizador por arquitectura y grupo (si hay mas de un valor por celda, difieren entre corridas):")
        print(O.groupby(["arquitectura", "grupo"])[oc].agg(lambda v: sorted(set(map(str, v)))).to_string())


if __name__ == "__main__":
    main()
