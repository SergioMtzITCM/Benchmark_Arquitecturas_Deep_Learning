#!/usr/bin/env python3
"""aggregate_results.py -- agrega los resultados YA GUARDADOS por el benchmark y genera lo que pide el Revisor 1.

Lee, por arquitectura, los archivos que main_benchmark.py/evaluation.py ya escriben:
    <raiz_arq>/Frac_<f>/Seed_<s>/IDD_classification_report.csv
    <raiz_arq>/Frac_<f>/Seed_<s>/ODD_classification_report.csv
y, si existen (requieren el parche de evaluation.py descrito en el informe), tambien
    <raiz_arq>/Frac_<f>/Seed_<s>/IDD_confusion_matrix.npy  /  ODD_confusion_matrix.npy   (matriz 31x31 de CONTEOS; filas = real)

No requiere torch. Salidas en --out:
    resultados_por_corrida.csv     100 corridas x 2 dominios: exactitud, F1 macro, exactitud balanceada (recall macro),
                                   exactitud estandarizada al prior de IFCB (suma_k pi_k * recall_k), n de prueba
    resumen_por_configuracion.csv  media, desviacion (ddof=0, como benchmark_summary.csv) y (ddof=1) por arquitectura x fraccion x dominio
    tablas_3_4_formato.csv         cadenas "media ± sigma" (redondeo, NO truncamiento) listas para las Tablas 3 y 4
    diferencias_pareadas.csv       diferencia por semilla entre pares de arquitecturas (misma particion): media, sd, min, max, n(+), IC95% t
    retencion.csv                  F1 macro (fraccion/100 %) por arquitectura y dominio, y por semilla
    retencion_diferencias_pareadas.csv  diferencia de retencion por semilla entre pares de arquitecturas: media, sd, min, max, n(+), IC95% t
    por_clase_<dominio>.csv        precision/recall/F1 medios y soporte medio por clase (arquitectura x fraccion), con nombre de especie
    leyenda_clases.csv             indice -> etiqueta original -> especie
    conteo_predicciones_<dom>.csv  (si hay .npy) predicciones por clase (suma de columnas) media entre semillas
    matriz_confusion_<dom>_<arq>_<frac>.csv  (si hay .npy) matriz 31x31 media de semillas, normalizada por fila (valores exactos)
    Figuras/matrices_confusion_idd.{pdf,png} y matrices_confusion_ood.{pdf,png}   (si hay .npy; solo las arquitecturas con matrices)

Uso:
  python aggregate_results.py --csv_idd ./In_Distribution_Dataset/IDD_labels.csv --out ./analisis \
      --roots ResNet-18=./ResNet_Benchmark_Results MobileNetV2=./MobileNet_Benchmark_Results \
              MicroViT=./MicroViT_Benchmark_Results ViT=./ViT_Benchmark_Results
Si no se da NOMBRE=, el nombre se deriva del directorio (como en visualization.py).
Nota: la exactitud, el F1 macro y la exactitud balanceada se recalculan desde los reportes por clase y se comparan con
la fila 'macro avg' del reporte; cualquier discrepancia se avisa por pantalla.
"""
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd

FRACS = [1.0, 0.5, 0.25, 0.10, 0.05]
SEEDS = [42, 183, 320, 543, 999]
DOMAINS = {"IDD": "IDD", "OOD": "ODD"}  # dominio -> prefijo de archivo usado por main_benchmark.py
SUMMARY_ROWS = ("accuracy", "macro avg", "weighted avg")
METRICS = ["accuracy", "macro_f1", "balanced_acc", "acc_prior_ifcb"]


def parse_roots(items):
    out = {}
    for it in items:
        if "=" in it:
            name, path = it.split("=", 1)
        else:
            path = it
            name = (os.path.basename(os.path.normpath(path)).replace("_Benchmark_Results", "")
                    .replace("_results", "").replace("_benchmark", ""))
        out[name] = path
    return out


def run_dir(root, f, s):
    return os.path.join(root, f"Frac_{f}", f"Seed_{s}")


def load_report(path):
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    return df.loc[~df.index.isin(SUMMARY_ROWS)], df


def run_metrics(per_class, full, prior_ifcb):
    """Metricas desde el reporte por clase (la fila 'accuracy' repite la exactitud en todas las columnas, no se usa)."""
    sup = per_class["support"].astype(float)
    rec = per_class["recall"].astype(float)
    f1 = per_class["f1-score"].astype(float)
    acc = float((rec * sup).sum() / sup.sum())
    macro_f1 = float(f1.mean())
    has = sup > 0
    bal = float(rec[has].mean())
    pri = None
    if prior_ifcb is not None:
        common = [c for c in per_class.index if c in prior_ifcb.index]
        pi = prior_ifcb.loc[common] / prior_ifcb.loc[common].sum()
        pri = float((pi * rec.loc[common]).sum())
    chk = []
    if "macro avg" in full.index:
        if abs(full.loc["macro avg", "f1-score"] - macro_f1) > 1e-9:
            chk.append("F1 macro recalculado != 'macro avg'")
    if "accuracy" in full.index:
        if abs(full.loc["accuracy", "f1-score"] - acc) > 1e-9:
            chk.append("exactitud recalculada != 'accuracy'")
    return dict(accuracy=acc, macro_f1=macro_f1, balanced_acc=bal, acc_prior_ifcb=pri, n=int(sup.sum()), n_clases=int(has.sum())), chk


def retention_pairs(R, archs, fractions, domains=("IDD", "OOD")):
    """Diferencia de retencion por semilla entre pares de arquitecturas (misma particion).
    retencion(semilla) = F1 macro con la fraccion / F1 macro con el 100 % (misma arquitectura y semilla)."""
    from scipy import stats
    base = 1.0 if 1.0 in fractions else max(fractions)
    rows = []
    for dom in domains:
        for f in fractions:
            if f == base:
                continue
            ret = {}
            for arch in archs:
                sub = R[(R.arquitectura == arch) & (R.dominio == dom)]
                num = sub[sub.fraccion == f].set_index("semilla")["macro_f1"]
                den = sub[sub.fraccion == base].set_index("semilla")["macro_f1"]
                seeds = sorted(set(num.index) & set(den.index))
                ret[arch] = (num.loc[seeds] / den.loc[seeds]).astype(float)
            for A, B in itertools.combinations(archs, 2):
                seeds = sorted(set(ret[A].index) & set(ret[B].index))
                if len(seeds) < 2:
                    continue
                d = (ret[A].loc[seeds] - ret[B].loc[seeds]).values
                n = len(d)
                sd = d.std(ddof=1)
                half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
                rows.append(dict(dominio=dom, fraccion=f, A=A, B=B, n_semillas=n, dif_retencion_media_A_menos_B=d.mean(), dif_sd=sd,
                                 dif_min=d.min(), dif_max=d.max(), n_semillas_A_mayor=int((d > 0).sum()),
                                 ic95_inf=d.mean() - half, ic95_sup=d.mean() + half))
    return pd.DataFrame(rows)


def fmt(m, s):
    return f"{m:.4f} ± {s:.4f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--csv_idd", required=True, help="IDD_labels.csv (para nombres de especie y prior de IFCB)")
    ap.add_argument("--out", default="./analisis")
    ap.add_argument("--ddof", type=int, default=0, choices=[0, 1], help="ddof para las cadenas de las Tablas 3/4 (el articulo uso 0)")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--fractions", type=float, nargs="+", default=FRACS)
    a = ap.parse_args()

    roots = parse_roots(a.roots)
    os.makedirs(os.path.join(a.out, "Figuras"), exist_ok=True)

    meta = pd.read_csv(a.csv_idd)
    labels_sorted = sorted(meta["label"].unique())
    species = meta.drop_duplicates("label").set_index("label")["species"].to_dict()
    # prior de IFCB: proporcion de cada clase en el conjunto IFCB completo (referencia fija); la prueba IDD es estratificada, asi que es equivalente
    prior = meta["label"].value_counts().rename(index=lambda x: str(x)).astype(float)
    leyenda = pd.DataFrame({"indice": range(len(labels_sorted)), "label": labels_sorted, "species": [species[l] for l in labels_sorted]})
    leyenda.to_csv(os.path.join(a.out, "leyenda_clases.csv"), index=False)

    runs, pcs, warns = [], [], []
    for arch, root in roots.items():
        for f in a.fractions:
            for s in a.seeds:
                d = run_dir(root, f, s)
                for dom, pref in DOMAINS.items():
                    p = os.path.join(d, f"{pref}_classification_report.csv")
                    if not os.path.exists(p):
                        warns.append(f"FALTA {p}")
                        continue
                    pc, full = load_report(p)
                    m, chk = run_metrics(pc, full, prior)
                    for c in chk:
                        warns.append(f"{p}: {c}")
                    runs.append(dict(arquitectura=arch, fraccion=f, semilla=s, dominio=dom, **m))
                    t = pc[["precision", "recall", "f1-score", "support"]].copy()
                    t.index.name = "label"
                    t = t.reset_index()
                    t["arquitectura"], t["fraccion"], t["semilla"], t["dominio"] = arch, f, s, dom
                    pcs.append(t)
    if not runs:
        sys.exit("No se encontro ningun reporte. Revisa --roots.\n" + "\n".join(warns[:5]))
    R = pd.DataFrame(runs)
    R.to_csv(os.path.join(a.out, "resultados_por_corrida.csv"), index=False)

    # ---- resumen por configuracion
    g = R.groupby(["arquitectura", "fraccion", "dominio"])
    rows = []
    for (arch, f, dom), sub in g:
        row = dict(arquitectura=arch, fraccion=f, dominio=dom, n_semillas=len(sub))
        for mtr in METRICS:
            v = sub[mtr].astype(float).values
            row[f"{mtr}_media"] = v.mean()
            row[f"{mtr}_sd_ddof0"] = v.std(ddof=0)
            row[f"{mtr}_sd_ddof1"] = v.std(ddof=1) if len(v) > 1 else np.nan
        rows.append(row)
    S = pd.DataFrame(rows).sort_values(["dominio", "arquitectura", "fraccion"], ascending=[True, True, False])
    S.to_csv(os.path.join(a.out, "resumen_por_configuracion.csv"), index=False)

    # ---- cadenas para las Tablas 3 y 4
    cad = []
    for _, r in S.iterrows():
        cad.append(dict(dominio=r["dominio"], arquitectura=r["arquitectura"], fraccion=r["fraccion"],
                        F1_macro=fmt(r["macro_f1_media"], r[f"macro_f1_sd_ddof{a.ddof}"]),
                        Exactitud=fmt(r["accuracy_media"], r[f"accuracy_sd_ddof{a.ddof}"]),
                        Exactitud_balanceada=fmt(r["balanced_acc_media"], r[f"balanced_acc_sd_ddof{a.ddof}"]),
                        Exactitud_prior_IFCB=fmt(r["acc_prior_ifcb_media"], r[f"acc_prior_ifcb_sd_ddof{a.ddof}"])))
    pd.DataFrame(cad).to_csv(os.path.join(a.out, "tablas_3_4_formato.csv"), index=False)

    # ---- diferencias pareadas por semilla (misma particion para todas las arquitecturas)
    from scipy import stats
    pr = []
    archs = list(roots.keys())
    for dom in DOMAINS:
        for f in a.fractions:
            for A, B in itertools.combinations(archs, 2):
                for mtr in ["macro_f1", "accuracy", "balanced_acc", "acc_prior_ifcb"]:
                    ra = R[(R.arquitectura == A) & (R.fraccion == f) & (R.dominio == dom)].set_index("semilla")[mtr]
                    rb = R[(R.arquitectura == B) & (R.fraccion == f) & (R.dominio == dom)].set_index("semilla")[mtr]
                    seeds = sorted(set(ra.index) & set(rb.index))
                    if len(seeds) < 2:
                        continue
                    d = (ra.loc[seeds] - rb.loc[seeds]).astype(float).values
                    n = len(d)
                    sd = d.std(ddof=1)
                    half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
                    pr.append(dict(dominio=dom, fraccion=f, metrica=mtr, A=A, B=B, n_semillas=n, dif_media_A_menos_B=d.mean(),
                                   dif_sd=sd, dif_min=d.min(), dif_max=d.max(), n_semillas_A_mayor=int((d > 0).sum()),
                                   ic95_inf=d.mean() - half, ic95_sup=d.mean() + half))
    pd.DataFrame(pr).to_csv(os.path.join(a.out, "diferencias_pareadas.csv"), index=False)

    # ---- retencion F1 macro (fraccion / 100 %)
    ret = []
    base = 1.0 if 1.0 in a.fractions else max(a.fractions)
    for dom in DOMAINS:
        for arch in archs:
            sub = R[(R.arquitectura == arch) & (R.dominio == dom)]
            for f in a.fractions:
                if f == base:
                    continue
                num = sub[sub.fraccion == f].set_index("semilla")["macro_f1"]
                den = sub[sub.fraccion == base].set_index("semilla")["macro_f1"]
                seeds = sorted(set(num.index) & set(den.index))
                if not seeds:
                    continue
                ratio_means = num.mean() / den.mean()
                per_seed = (num.loc[seeds] / den.loc[seeds]).values
                ret.append(dict(dominio=dom, arquitectura=arch, fraccion=f, retencion_de_medias=ratio_means,
                                retencion_por_semilla_media=per_seed.mean(), retencion_por_semilla_sd=per_seed.std(ddof=1) if len(per_seed) > 1 else np.nan))
    pd.DataFrame(ret).to_csv(os.path.join(a.out, "retencion.csv"), index=False)
    retention_pairs(R, archs, a.fractions).to_csv(os.path.join(a.out, "retencion_diferencias_pareadas.csv"), index=False)

    # ---- por clase
    P = pd.concat(pcs, ignore_index=True)
    P["species"] = P["label"].map(lambda x: species.get(int(x), x) if str(x).lstrip("-").isdigit() else x)
    for dom in DOMAINS:
        Q = P[P.dominio == dom]
        agg = Q.groupby(["arquitectura", "fraccion", "label", "species"]).agg(
            precision_media=("precision", "mean"), recall_media=("recall", "mean"), f1_media=("f1-score", "mean"),
            f1_sd=("f1-score", lambda v: v.std(ddof=1)), soporte_medio=("support", "mean")).reset_index()
        agg.to_csv(os.path.join(a.out, f"por_clase_{dom.lower()}.csv"), index=False)

    # ---- matrices de confusion (si hay .npy)
    figs = _confusion(a, roots, archs, leyenda)

    print(f"Corridas leidas: {len(R)} (esperadas {len(archs) * len(a.fractions) * len(a.seeds) * 2})")
    for w in warns[:20]:
        print("AVISO:", w)
    if len(warns) > 20:
        print(f"... {len(warns) - 20} avisos mas")
    print("Escrito en", os.path.abspath(a.out), "| figuras:", figs or "ninguna (faltan .npy)")


def _plot_confusion(mats, archs, show_f, C, out_base, dom_name):
    """Dibuja SOLO las arquitecturas que tienen matriz (filas) x fracciones (columnas), con una barra de color delgada.
    mats[(arch, f)] = matriz CxC normalizada por fila (media de semillas). Devuelve la ruta del PDF."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                         "pdf.fonttype": 42, "axes.unicode_minus": False})
    rows = [arch for arch in archs if any((arch, f) in mats for f in show_f)]
    if not rows:
        return None
    nr, nc = len(rows), len(show_f)
    fig, axes = plt.subplots(nr, nc, figsize=(3.45 * nc + 0.55, 3.25 * nr + 0.35), squeeze=False, constrained_layout=True)
    im = None
    ticks = [0, 4, 9, 14, 19, 24, C - 1]
    for i, arch in enumerate(rows):
        for j, f in enumerate(show_f):
            ax = axes[i][j]
            if (arch, f) not in mats:
                ax.axis("off")
                continue
            im = ax.imshow(mats[(arch, f)], vmin=0, vmax=1, cmap="Blues", interpolation="nearest")
            ax.set_title(f"{arch}, {int(round(f * 100))}% de los datos", fontsize=9, loc="left")
            ax.set_xticks(ticks); ax.set_yticks(ticks)
            ax.set_xticklabels([str(t + 1) for t in ticks], fontsize=7); ax.set_yticklabels([str(t + 1) for t in ticks], fontsize=7)
            ax.tick_params(length=2, width=0.5)
            if j == 0:
                ax.set_ylabel("Clase real (N.\u00ba)", fontsize=8)
            if i == nr - 1:
                ax.set_xlabel("Clase predicha (N.\u00ba)", fontsize=8)
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.035, pad=0.02, aspect=28)
    cb.set_label("Fracci\u00f3n de la clase real (media de las semillas)", fontsize=8)
    cb.ax.tick_params(labelsize=7, length=2, width=0.5)
    fig.savefig(out_base + ".pdf"); fig.savefig(out_base + ".png", dpi=300)
    plt.close(fig)
    return out_base + ".pdf"


def _confusion(a, roots, archs, leyenda):
    made = []
    show_f = [f for f in (1.0, 0.05) if f in a.fractions]
    C = len(leyenda)
    for dom, pref in DOMAINS.items():
        mats, counts = {}, []
        for arch in archs:
            for f in a.fractions:
                ms = []
                for s in a.seeds:
                    p = os.path.join(run_dir(roots[arch], f, s), f"{pref}_confusion_matrix.npy")
                    if os.path.exists(p):
                        ms.append(np.load(p))
                if len(ms) == len(a.seeds):
                    if any(m.shape != (C, C) for m in ms):
                        print(f"AVISO: {arch} {f} {dom}: forma {ms[0].shape} != ({C},{C}); guarda la matriz con labels=np.arange({C})")
                        continue
                    rown = [m / np.maximum(m.sum(axis=1, keepdims=True), 1) for m in ms]
                    mats[(arch, f)] = np.mean(rown, axis=0)
                    pred = np.mean([m.sum(axis=0) for m in ms], axis=0)
                    for i in range(C):
                        counts.append(dict(arquitectura=arch, fraccion=f, indice=i, species=leyenda.species[i], predicciones_medias=pred[i]))
                    # matriz numerica exacta (media de las semillas, normalizada por fila) para poder reproducir/rehacer la figura
                    names = [f"{i + 1} {leyenda.species[i]}" for i in range(C)]
                    pd.DataFrame(mats[(arch, f)], index=names, columns=[str(i + 1) for i in range(C)]).to_csv(
                        os.path.join(a.out, f"matriz_confusion_{dom.lower()}_{arch}_{int(round(f * 100))}.csv"), float_format="%.6f")
        if counts:
            pd.DataFrame(counts).to_csv(os.path.join(a.out, f"conteo_predicciones_{dom.lower()}.csv"), index=False)
        out = _plot_confusion(mats, archs, show_f, C, os.path.join(a.out, "Figuras", f"matrices_confusion_{dom.lower()}"), dom)
        if out:
            made.append(out)
    return made


if __name__ == "__main__":
    main()
