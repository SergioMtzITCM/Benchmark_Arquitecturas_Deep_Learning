#!/usr/bin/env python3
"""collect_environment.py -- imprime, en un solo bloque, los datos de entorno que el Revisor 1 pide para la Seccion 3.6.

Ejecutar EN EL EQUIPO DE ENTRENAMIENTO y DENTRO DEL ENTORNO (conda/venv) con el que se entreno:
    python collect_environment.py            # desde la raiz del repositorio del codigo (para obtener el commit)
Copiar la salida en la Seccion 3.6 del articulo (y guardarla en el material complementario).

Solo usa la biblioteca estandar; los paquetes que no encuentre los marca como "no instalado".
"""
import importlib
import os
import platform
import re
import shutil
import subprocess
import sys


def run(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"(error: {e})"


def os_release():
    try:
        d = dict(l.rstrip().split("=", 1) for l in open("/etc/os-release") if "=" in l)
        return d.get("PRETTY_NAME", "").strip('"')
    except OSError:
        return platform.platform()


def cpu_info():
    out = run("lscpu")
    model = re.findall(r"^Model name:\s*(.+)$", out, flags=re.M)
    sockets = re.findall(r"^Socket\(s\):\s*(.+)$", out, flags=re.M)
    cores = re.findall(r"^Core\(s\) per socket:\s*(.+)$", out, flags=re.M)
    threads = re.findall(r"^Thread\(s\) per core:\s*(.+)$", out, flags=re.M)
    return (model[0].strip() if model else "(lscpu no disponible)",
            sockets[0].strip() if sockets else "?", cores[0].strip() if cores else "?", threads[0].strip() if threads else "?")


def pkg(name, attr="__version__"):
    try:
        m = importlib.import_module(name)
        return str(getattr(m, attr, "desconocida"))
    except Exception:  # noqa: BLE001
        return "no instalado"


def main():
    print("=== Sistema ===")
    print("Sistema operativo :", os_release())
    print("Nucleo            :", platform.release())
    model, sockets, cores, threads = cpu_info()
    print("CPU (Model name)  :", model)
    print(f"  sockets={sockets}  nucleos por socket={cores}  hilos por nucleo={threads}")
    mem = run("grep MemTotal /proc/meminfo")
    kb = re.findall(r"(\d+)", mem)
    if kb:
        print(f"RAM total         : {int(kb[0]) / 1024 / 1024:.1f} GiB")
    print("\n=== GPU ===")
    if shutil.which("nvidia-smi"):
        print(run("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader"))
        first = run("nvidia-smi").splitlines()
        for l in first[:4]:
            if "CUDA Version" in l:
                print("CUDA (segun controlador):", re.findall(r"CUDA Version:\s*([\d.]+)", l)[0])
    else:
        print("nvidia-smi no disponible")
    if shutil.which("nvcc"):
        print("nvcc :", run("nvcc --version | tail -n 1"))
    print("\n=== Python y paquetes ===")
    print("Python        :", sys.version.split()[0])
    for name in ("torch", "torchvision", "numpy", "pandas", "scipy", "sklearn", "cv2", "h5py", "matplotlib", "tqdm"):
        print(f"{name:<14}: {pkg(name)}")
    try:
        import torch
        print("torch.version.cuda     :", torch.version.cuda)
        print("cuDNN                  :", torch.backends.cudnn.version())
        print("cuda disponible        :", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("GPU (torch)            :", torch.cuda.get_device_name(0))
        print("cudnn.deterministic    :", torch.backends.cudnn.deterministic, "| cudnn.benchmark:", torch.backends.cudnn.benchmark)
    except Exception as e:  # noqa: BLE001
        print("(torch no disponible en este entorno:", e, ")")
    print("\n=== Codigo ===")
    if os.path.isdir(".git") or run("git rev-parse --is-inside-work-tree") == "true":
        print("commit :", run("git rev-parse HEAD"))
        print("rama   :", run("git rev-parse --abbrev-ref HEAD"))
        st = run("git status --porcelain")
        print("cambios sin confirmar:", "NINGUNO" if not st else "SI (el commit no describe exactamente el codigo ejecutado)")
    else:
        print("No es un repositorio git: guardar una copia del codigo y registrar la fecha de la version usada.")
    print("\nNota: si los resultados se obtuvieron en entornos distintos (p. ej., antes y despues de corregir el ViT), ejecutar este script en cada uno.")


if __name__ == "__main__":
    main()
