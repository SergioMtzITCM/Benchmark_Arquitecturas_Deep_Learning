import os
import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from typing import Tuple
from sklearn.model_selection import train_test_split

class _MyDataset(Dataset):
    def __init__(self,
                 h5_path: str,
                 dataframe: pd.DataFrame,
                 label_map: dict = None) -> None:
        
        self.h5_path = h5_path
        
        self.df = dataframe.copy().reset_index(drop = True)

        # Re-mapeo Dinámico
        if label_map is None:
            # Modo Entrenamiento
            unique_labels = sorted(self.df["label"].unique())
            self.label_map = {orig: new_idx for new_idx, orig in enumerate(unique_labels)}
        else:
            # Modo Validación / Test (In y Out Distribution): Usar diccionario heredado
            self.label_map = label_map
            # Filtrar clases que el modelo conoce
            known_classes = self.df["label"].isin(self.label_map.keys())
            self.df = self.df[known_classes].reset_index(drop = True)

        self.length = len(self.df)

        # Punteros para carga perezosa (lazy loading) en multiprocessing
        self.h5_file = None
        self.images_dataset = None

    def _open_hdf5(self):
        """Abre el archivo HDF5 solo cuando un worker lo necesita (Lazy Loading)."""
        if self.h5_file is None:
            self.h5_file = h5py.File(self.h5_path, 'r')
            self.images_dataset = self.h5_file['images']

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # 1. Asegurar que el archivo HDF5 está abierto en el worker actual
        self._open_hdf5()

        # 2. Extraer el Índice Original del Archivo HDF5
        real_h5_idx = int(self.df.iloc[idx]["h5_index"])

        # 3. Leer el Array de Numpy
        image_np = self.images_dataset[real_h5_idx]

        # 3. Convertir a Tensor
        image_tensor = torch.from_numpy(image_np)
        image_tensor = image_tensor.to(torch.float32)

        # 4. Extraer Etiqueta Original y Mapearla a una Continua
        orig_label = self.df.iloc[idx]["label"]
        mapped_label = self.label_map[orig_label]

        # 5. Convertir a Tensor
        label_tensor = torch.tensor(mapped_label, dtype = torch.long)

        return image_tensor, label_tensor


def get_in_distribution_dataset(h5_path: str,
                                csv_path: str,
                                train_size: float = 0.7,
                                train_fraction: float = 1.0,
                                batch_size: int = 32,
                                seed: int = 42,
                                num_workers: int = 4,
                                prefetch_factor: int = 3) -> Tuple[DataLoader, DataLoader, DataLoader, dict]:
    """
    Crea los DataLoaders de Train, Val y Test para los datos In-Distribution.
    """

    # 1. Cargar metadatos
    df = pd.read_csv(csv_path)

    # 2. Hacer primer split para entrenamiento usando stratify
    train_df, val_test_df = train_test_split(
            df,
            train_size = train_size,
            stratify = df["label"],
            random_state = seed
    )

    # 3. Segundo split dividiendo conjunto de test y validación
    val_df, test_df = train_test_split(
            val_test_df,
            test_size = 0.5,
            stratify = val_test_df["label"],
            random_state = seed
    )

    # 4. Reducir el conjunto de entrenamiento a la fracción especificada.
    # Esto con el fin de simular condiciones de datos limitados.
    if train_fraction < 1.0:
        train_df, _ = train_test_split(
                train_df,
                train_size = train_fraction,
                stratify = train_df["label"],
                random_state = seed
        )

    # 5. Crear Datasets
    train_dataset = _MyDataset(h5_path, train_df)
    # Extraer el diccionario maestro
    master_label_map = train_dataset.label_map

    val_dataset = _MyDataset(h5_path, val_df, label_map = master_label_map)
    test_dataset = _MyDataset(h5_path, test_df, label_map = master_label_map)

    # 6. Crear DataLoaders
    train_loader = DataLoader(train_dataset,
                              batch_size = batch_size,
                              shuffle = True,
                              num_workers = num_workers,
                              pin_memory = True,
                              prefetch_factor = prefetch_factor)

    val_loader = DataLoader(val_dataset,
                            batch_size = batch_size,
                            shuffle = False,
                            num_workers = num_workers,
                            pin_memory = True,
                            prefetch_factor = prefetch_factor)

    test_loader = DataLoader(test_dataset,
                             batch_size = batch_size,
                             shuffle = False,
                             num_workers = num_workers,
                             pin_memory = True,
                             prefetch_factor = prefetch_factor)

    return train_loader, val_loader, test_loader, master_label_map

def get_out_distribution_dataset(h5_path: str,
                                 csv_path: str,
                                 label_map: dict,
                                 batch_size: int = 32,
                                 num_workers: int = 4,
                                 prefetch_factor: int = 3) -> DataLoader:
    """
    Crea el DataLoader para los datos Out-of-Distribution.
    Se inyecta el label_map del conjunto de entrenamiento para alinear las clases
    y filtrar automáticamente las especies no vistas.
    """

    df = pd.read_csv(csv_path)

    ood_test_dataset = _MyDataset(
            h5_path = h5_path,
            dataframe = df,
            label_map = label_map
    )

    ood_loader = DataLoader(
            ood_test_dataset,
            batch_size = batch_size,
            shuffle = False,
            num_workers = num_workers,
            pin_memory = True,
            prefetch_factor = prefetch_factor
    )

    return ood_loader




