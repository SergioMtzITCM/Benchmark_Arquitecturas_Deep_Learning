import os
from os.path import isdir
import cv2
import numpy as np
import h5py
from h5py import Dataset
import pandas as pd

def get_leaf_directories_with_images(base_dirs: list) -> list:
    """
    Busca recursivamente todos los directorios que contengan imágenes    
    """
    leaf_dirs = []
    extensions = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")
    
    for base_dir in base_dirs:
        if not os.path.exists(base_dir):
            print(f"Advertencia: El directorio base {base_dir} no existe.")
            continue
            
        for root, dirs, files in os.walk(base_dir):
            if any(f.lower().endswith(extensions) for f in files):
                leaf_dirs.append(root)
                
    return leaf_dirs

def generate_global_species_map(base_directories: list) -> dict:
    """
    Escanea dinámicamente múltiples directorios base para construir un diccionario
    global de clases (especies).
    """

    species_set = set()
    leaf_dirs = get_leaf_directories_with_images(base_directories)
    
    for leaf in leaf_dirs:
        # El nombre de la carpeta final es siempre la especie
        species = os.path.basename(os.path.normpath(leaf))
        species_set.add(species)

    sorted_species = sorted(list(species_set))
    return {species: idx + 1 for idx, species in enumerate(sorted_species)}
    
def get_dynamic_structure(target_dirs: list, species_map: dict):
    """
    Explora la estructura jerárquica
    """
    
    directory_info = []
    leaf_dirs = get_leaf_directories_with_images(target_dirs)

    for leaf in leaf_dirs:
        path_parts = os.path.normpath(leaf).split(os.sep)
        
        # Deducción dinámica hacia atrás
        species = path_parts[-1]
        instrument = path_parts[-2] if len(path_parts) > 1 else "Unknown_Inst"
        env_name = path_parts[-3] if len(path_parts) > 2 else "Unknown_Env"

        if species in species_map:
            directory_info.append(
                    {"path": leaf,
                     "environment": env_name,
                     "instrument": instrument,
                     "species": species}
            )

    return directory_info
    
def preprocessing_labeled_images_to_h5(dir_info: dict,
                                       label: int,
                                       h5_dataset: Dataset,
                                       current_idx: int):
    """
    Guarda la imagen, recolecta metadatos y etiqueta para labels.
    """

    extensions = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")
    directory = dir_info['path']
    archives = [f for f in os.listdir(directory) if f.lower().endswith(extensions)]

    if not archives:
        return 0, []

    csv_rows = []
    saved_count = 0

    for archive in archives:
        root = os.path.join(directory, archive)
        img = cv2.imread(root)

        if img is None:
            continue
            
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        if len(img_rgb.shape) == 2:               
            img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_GRAY2RGB)
        elif img_rgb.shape[2] == 1:               
            img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_GRAY2RGB)
            
        img_resized = cv2.resize(img_rgb, (224, 224), interpolation = cv2.INTER_AREA)
        img_float = img_resized.astype(np.float32) / 255.0
        img_chw = np.transpose(img_float, (2, 0, 1))

        # Insertar en HDF5
        h5_dataset[current_idx + saved_count] = img_chw
        
        # Guardar metadatos de la imagen actual
        csv_rows.append({
            'h5_index': current_idx + saved_count,
            'image_path': root,
            'environment': dir_info['environment'],
            'instrument': dir_info['instrument'],
            'species': dir_info['species'],
            'label': label
        })
        
        saved_count += 1
        
    return saved_count, csv_rows

def build_h5_dataset(target_dirs: list,
                     output_h5_path: str,
                     global_species_map: dict = None):
    """
    Crea el archivo HDF5 y el CSV de etiquetas escaneando dinámicamente los directorios
    objetivo.
    """
    
    if global_species_map is None:
        print("Generando mapeo de especies local (solo para estos directorios)...")
        global_species_map = generate_global_species_map(target_dirs)

    dir_info_list = get_dynamic_structure(target_dirs, global_species_map)

    if not dir_info_list:
        print("No se encontraron subcarpetas válidas para procesar.")
        return


    total_images = 0
    extensions = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")
    for info in dir_info_list:
        total_images += len([f for f in os.listdir(info['path']) if f.lower().endswith(extensions)])
        
    if total_images == 0:
        print("No hay imágenes para procesar.")
        return
        
    os.makedirs(os.path.dirname(output_h5_path) or '.', exist_ok = True)
    all_csv_rows = []
    
    print(f"Calculando espacio y creando archivo {output_h5_path} para {total_images} imágenes...")
    with h5py.File(output_h5_path, "w") as h5f:
        dataset = h5f.create_dataset(
            'images',
            shape = (total_images, 3, 224, 224),
            dtype = np.float32,
            chunks = (1, 3, 224, 224) 
        )
        
        current_idx = 0
        for info in dir_info_list:
            label = global_species_map[info['species']]
            print(f"Procesando [{info['environment']}/{info['instrument']}/{info['species']}] - Label: {label}")
            
            guardadas, rows = preprocessing_labeled_images_to_h5(info, label, dataset, current_idx)
            all_csv_rows.extend(rows)
            current_idx += guardadas
            
    # Extraer el nombre base del h5 para nombrar el csv correspondientemente
    base_name = os.path.splitext(os.path.basename(output_h5_path))[0]
    output_dir = os.path.dirname(output_h5_path) or '.'
    csv_path = os.path.join(output_dir, f'{base_name}_labels.csv')
    
    df = pd.DataFrame(all_csv_rows)
    df.to_csv(csv_path, index = False)
    
    print(f"\nProceso completado. Total guardadas en HDF5: {current_idx}")
    print(f"Archivo CSV de etiquetas y metadatos guardado en: {csv_path}")

if __name__ == "__main__":

    dir_sea = "./DAPlankton/DAPlankton_sea"
    dir_lab = "./DAPlankton/DAPlankton_lab"

    all_directories = [dir_sea, dir_lab]
    global_map = generate_global_species_map(all_directories)
    print("Mapeo global generado con éxito.")

    # Construir conjunto de datos In Distribution
    build_h5_dataset(
        target_dirs = ["./DAPlankton/DAPlankton_sea/IFCB/"],
        output_h5_path = "./In_Distribution_Dataset/IDD.h5",
        global_species_map = global_map
    )

    # Construir conjunto de datos Out Distribution
    build_h5_dataset(
        target_dirs = ["./DAPlankton/DAPlankton_sea/CS/"],
        output_h5_path = "./Out_Distribution_Dataset/ODD.h5",
        global_species_map = global_map
    )

