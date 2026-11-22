#!/usr/bin/env python3
"""verify_lr_schedule.py -- imprime la tasa de aprendizaje EFECTIVA de cada epoca para LinearLR + CosineAnnealingLR encadenados con SequentialLR.

Sirve para (a) comprobar lo que dice la Seccion 3.6 (milestone = 5 en todas las ejecuciones) y (b) comparar con la receta nominal.

La tasa de la epoca e (1..30) es la que se usa al entrenar esa epoca: el scheduler avanza UNA vez al final de cada epoca (trainer.py).

Si torch esta instalado, se construye el scheduler real y se compara con la formula cerrada (columna 'torch'); si no, solo se usa la formula cerrada.
La formula cerrada (derivada de la implementacion de PyTorch):
   epoca e <= milestone:  lr = base * (sf + (1 - sf) * min(e - 1, W) / W)                       [LinearLR]
   epoca e  > milestone:  lr = eta_min + (base - eta_min) * (1 + cos(pi * (e - milestone - 1) / T_max)) / 2   [CosineAnnealingLR tras step(0)]
   con T_max = EPOCHS - W.  (El coseno arranca en base en la epoca milestone + 1 porque SequentialLR llama a cosine.step(0).)

Uso:
   python verify_lr_schedule.py --preset vit            # 7.5e-4, sf=0.1, W=7  (W A CONFIRMAR)
   python verify_lr_schedule.py --preset microvit       # 7.5e-4, sf=0.15, W=5 (W A CONFIRMAR)
   python verify_lr_schedule.py --preset cnn            # 1e-3,  sf=0.2,  W=3  (W A CONFIRMAR)
   python verify_lr_schedule.py --base 1e-3 --sf 0.2 --warmup 3 --milestone 5
   python verify_lr_schedule.py --preset vit --milestone 7   # como habria sido con milestone = calentamiento
Los valores de W de los presets son los de la Tabla del Anexo A y NO estan confirmados: use los de su main_benchmark.py.
"""
import argparse
import math

PRESETS = {"vit": (7.5e-4, 0.1, 7), "microvit": (7.5e-4, 0.15, 5), "cnn": (1e-3, 0.2, 3)}


def closed_form(base, sf, W, milestone, epochs, eta_min):
    tmax = epochs - W
    out = []
    for e in range(1, epochs + 1):
        if e <= milestone:
            out.append(base * (sf + (1 - sf) * min(e - 1, W) / W))
        else:
            out.append(eta_min + (base - eta_min) * (1 + math.cos(math.pi * (e - milestone - 1) / tmax)) / 2)
    return out


def torch_schedule(base, sf, W, milestone, epochs, eta_min):
    import torch
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=base)
    warm = LinearLR(opt, start_factor=sf, total_iters=W)
    cos = CosineAnnealingLR(opt, T_max=epochs - W, eta_min=eta_min)
    sch = SequentialLR(opt, schedulers=[warm, cos], milestones=[milestone])
    out = []
    for _ in range(epochs):
        out.append(opt.param_groups[0]["lr"])
        opt.step()
        sch.step()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS))
    ap.add_argument("--base", type=float)
    ap.add_argument("--sf", type=float, help="start_factor del LinearLR")
    ap.add_argument("--warmup", type=int, help="WARMUP_EPOCHS = total_iters del LinearLR y se resta de T_max")
    ap.add_argument("--milestone", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--eta_min", type=float, default=1e-5)
    a = ap.parse_args()
    base, sf, W = PRESETS.get(a.preset, (None, None, None))
    base = a.base if a.base is not None else base
    sf = a.sf if a.sf is not None else sf
    W = a.warmup if a.warmup is not None else W
    if None in (base, sf, W):
        raise SystemExit("Indique --preset o --base, --sf y --warmup")
    cf = closed_form(base, sf, W, a.milestone, a.epochs, a.eta_min)
    try:
        tv = torch_schedule(base, sf, W, a.milestone, a.epochs, a.eta_min)
    except ImportError:
        tv = None
    print(f"base={base:g} start_factor={sf:g} WARMUP={W} milestone={a.milestone} T_max={a.epochs - W} eta_min={a.eta_min:g}")
    print("epoca   lr_formula" + ("      lr_torch      |dif|" if tv else "") )
    for i, v in enumerate(cf, 1):
        line = f"{i:5d}  {v:11.4e}"
        if tv:
            line += f"  {tv[i - 1]:11.4e}  {abs(tv[i - 1] - v):8.1e}"
        print(line)
    print(f"\nlr en la epoca {a.epochs}: {cf[-1]:.3e}  (minimo configurado {a.eta_min:g}; razon {cf[-1] / a.eta_min:.2f}x)")
    if tv:
        print("maxima diferencia formula/torch:", max(abs(x - y) for x, y in zip(cf, tv)))
    else:
        print("(torch no instalado: solo formula cerrada; ejecute en su entorno para compararla con el scheduler real)")


if __name__ == "__main__":
    main()
