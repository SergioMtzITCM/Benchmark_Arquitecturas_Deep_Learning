#!/usr/bin/env python3
"""export_splits.py -- exporta y verifica las particiones del protocolo (Revisor 1, puntos de particiones/reproducibilidad).

Reproduce LITERALMENTE la lógica de utils/data.py (get_in_distribution_dataset): tres llamadas a
sklearn.model_selection.train_test_split con random_state=semilla:
    1) train_size=0.7, stratify=label                    -> entrenamiento (100 %) / resto
    2) test_size=0.5, stratify=label sobre el resto      -> validación / prueba IDD
    3) si fracción < 1: train_size=fracción, stratify    -> submuestreo del entrenamiento
y NO requiere torch ni las imágenes: solo el CSV de etiquetas (IDD_labels.csv).

Salidas en --out:
  indices_seed<S>.csv        una fila por imagen IFCB: h5_index, label, species y banderas 0/1: val, test, train_100, train_50, ...
  tamanos.csv                semilla, fracción, n_train, n_val, n_test, lotes/época, actualizaciones (épocas x lotes), val/train
  conteos_por_clase.csv      formato largo: semilla, fracción, label, species, n_train
  tabla7_conteos_semilla<S>.csv  formato ancho (Anexo C, Tabla 7) para la semilla pedida (--tabla_semilla)
  verificacion.txt           anidamiento de subconjuntos, val/test fijos entre fracciones, no fuga, solapamiento entre semillas,
                             clases con menos de 5 imágenes de entrenamiento, y versiones de librerías.

Uso:  python export_splits.py --csv ./In_Distribution_Dataset/IDD_labels.csv --out ./splits
IMPORTANTE: los resultados de train_test_split dependen de la versión de scikit-learn; se registra en verificacion.txt.
"""
import argparse
import os
from math import ceil

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

FRACS = [1.0, 0.5, 0.25, 0.10, 0.05]
SEEDS = [42, 183, 320, 543, 999]


def split_once(df, seed, fraction):
    """Copia de la lógica de data.py (mismos parámetros y mismo orden de llamadas)."""
    train_df, val_test_df = train_test_split(df, train_size=0.7, stratify=df["label"], random_state=seed)
    val_df, test_df = train_test_split(val_test_df, test_size=0.5, stratify=val_test_df["label"], random_state=seed)
    if fraction < 1.0:
        train_df, _ = train_test_split(train_df, train_size=fraction, stratify=train_df["label"], random_state=seed)
    return train_df, val_df, test_df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="IDD_labels.csv (columnas: h5_index, image_path, environment, instrument, species, label)")
    ap.add_argument("--out", default="./splits")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--fractions", type=float, nargs="+", default=FRACS)
    ap.add_argument("--batch_size", type=int, default=192)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--tabla_semilla", type=int, default=42)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.csv)
    for col in ("h5_index", "label", "species"):
        if col not in df.columns:
            raise SystemExit(f"Falta la columna '{col}' en {a.csv}")
    if df["h5_index"].duplicated().any():
        raise SystemExit("h5_index duplicado en el CSV")
    sp = df.drop_duplicates("label").set_index("label")["species"].to_dict()
    labels_sorted = sorted(df["label"].unique())

    res = {}
    size_rows, count_rows = [], []
    for s in a.seeds:
        for f in a.fractions:
            tr, va, te = split_once(df, s, f)
            res[(s, f)] = (set(tr["h5_index"]), set(va["h5_index"]), set(te["h5_index"]))
            nb = ceil(len(tr) / a.batch_size)
            size_rows.append(dict(semilla=s, fraccion=f, n_train=len(tr), n_val=len(va), n_test=len(te),
                                  lotes_por_epoca=nb, actualizaciones=nb * a.epochs, val_sobre_train=round(len(va) / len(tr), 2)))
            vc = tr["label"].value_counts()
            for lab in labels_sorted:
                count_rows.append(dict(semilla=s, fraccion=f, label=lab, species=sp[lab], n_train=int(vc.get(lab, 0))))
    pd.DataFrame(size_rows).to_csv(os.path.join(a.out, "tamanos.csv"), index=False)
    cnt = pd.DataFrame(count_rows)
    cnt.to_csv(os.path.join(a.out, "conteos_por_clase.csv"), index=False)

    # índices por semilla (banderas 0/1)
    for s in a.seeds:
        out = df[["h5_index", "label", "species"]].copy()
        _, va, te = res[(s, a.fractions[0])]
        out["val"] = out["h5_index"].isin(res[(s, a.fractions[0])][1]).astype(int)
        out["test"] = out["h5_index"].isin(res[(s, a.fractions[0])][2]).astype(int)
        for f in a.fractions:
            out[f"train_{int(round(f * 100))}"] = out["h5_index"].isin(res[(s, f)][0]).astype(int)
        out.to_csv(os.path.join(a.out, f"indices_seed{s}.csv"), index=False)

    # tabla 7 (ancho) para una semilla
    if a.tabla_semilla in a.seeds:
        w = cnt[cnt["semilla"] == a.tabla_semilla].pivot(index=["label", "species"], columns="fraccion", values="n_train")
        w = w[sorted(w.columns, reverse=True)]  # 100 % -> 5 %
        w.columns = [f"{int(round(c * 100))}%" for c in w.columns]
        tot = df["label"].value_counts().rename("IFCB_total")
        w = w.reset_index().merge(tot, left_on="label", right_index=True)
        w.to_csv(os.path.join(a.out, f"tabla7_conteos_semilla{a.tabla_semilla}.csv"), index=False)

    # verificación
    L = []
    L.append(f"scikit-learn {sklearn.__version__} | pandas {pd.__version__} | numpy {np.__version__}")
    L.append(f"Imágenes IFCB: {len(df)} | clases: {len(labels_sorted)}")
    L.append("\n== val/test fijos entre fracciones (misma semilla) y sin fuga ==")
    for s in a.seeds:
        v0, t0 = res[(s, a.fractions[0])][1], res[(s, a.fractions[0])][2]
        fixed = all(res[(s, f)][1] == v0 and res[(s, f)][2] == t0 for f in a.fractions)
        leak = any((res[(s, f)][0] & v0) or (res[(s, f)][0] & t0) for f in a.fractions) or bool(v0 & t0)
        L.append(f"semilla {s}: val/test constantes entre fracciones = {fixed} | fuga train-val-test = {leak}")
    L.append("\n== anidamiento de subconjuntos (5 ⊂ 10 ⊂ 25 ⊂ 50 ⊂ 100) por semilla ==")
    order = sorted(a.fractions)
    for s in a.seeds:
        ch = [res[(s, f)][0] for f in order]
        nest = [ch[i] <= ch[i + 1] for i in range(len(ch) - 1)]
        ov = [round(len(ch[i] & ch[i + 1]) / len(ch[i]), 3) for i in range(len(ch) - 1)]
        L.append(f"semilla {s}: anidado = {nest} | fracción del subconjunto menor contenida en el mayor = {ov}")
    L.append("\n== solapamiento entre semillas (primera fracción) ==")
    for i, s1 in enumerate(a.seeds):
        for s2 in a.seeds[i + 1:]:
            r1, r2 = res[(s1, a.fractions[0])], res[(s2, a.fractions[0])]
            L.append(f"semillas {s1} vs {s2}: |val∩val|={len(r1[1] & r2[1])} | |test∩test|={len(r1[2] & r2[2])} | |train∩test(otra)|={len(r1[0] & r2[2])}")
    L.append("\n== clases con pocas imágenes de entrenamiento ==")
    for f in a.fractions:
        g = cnt[cnt["fraccion"] == f].groupby("species")["n_train"].min()
        low = g[g < 5].sort_values()
        L.append(f"fracción {f}: mín. por clase (entre semillas) = {int(g.min())}; clases con <5 imágenes: {dict(low)}")
    open(os.path.join(a.out, "verificacion.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nArchivos escritos en {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
