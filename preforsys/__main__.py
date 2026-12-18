if __name__ == '__main__':
    import argparse
    import os
    import numpy as np
    from PIL import Image
    import cv2
    from .processing import *
    from .analysis import *

    def positive_int(value):
        try:
            value = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError(
                "The amount of pixels must be a positive integer."
            )
        if value <= 0:
            raise argparse.ArgumentTypeError(
                "The amount of pixels must be a positive integer."
            )
        return value

    parser = argparse.ArgumentParser(description="preForsys command line interface.")
    
    parser.add_argument("-f", "--folder", type=str, required=True,
                        help="Path to the folder containing the input images.")

    parser.add_argument("-sf", "--save_folder", type=str,
                        help="Path to the output folder. Defaults to a copy of  \
                        the input folder with a '_fixed' suffix.",
                        default=None)
    
    parser.add_argument("-a", "--analyse", action="store_true",
                        help="Analyse all input images to identify issues in segmentations")
    
    parser.add_argument("-b", "--border", type=positive_int,
                        help="Add a border of the specified number of pixels to the images. Default is 2.",
                        const=2, default=None, nargs="?")
    
    parser.add_argument("-c", "--clusters", action="store_true",
                        help="Automatically detect multiple cell clusters and split \
                            each image into separate images, one per detected cluster.")
    
    parser.add_argument("-s", "--small_cells", action="store_true",
                        help="Automatically detect and remove small cells from the images.")
    
    parser.add_argument("-t", "--t_edges", action="store_true",
                        help="Detect and remove problematic edges.")

    args = parser.parse_args()

    #
    # Crear carpetas
    #
    if args.save_folder is not None:
        save_folder = args.save_folder
    else:
        save_folder = args.folder.rstrip("/\\") + "_fixed"
    
    os.makedirs(save_folder, exist_ok=True)
    print("Saving outputs at:", save_folder)
    

    # find microscopies
    sub_folders = sorted(
        x for x in os.listdir(args.folder)
        if os.path.isdir(os.path.join(args.folder, x))
    )

    segmentations = {}

    for sf in sub_folders:
        elements_in_sf = os.listdir(os.path.join(args.folder, sf))
        tif_elements = list(filter(lambda x: x.endswith(".tif"),
                                   elements_in_sf))
        npy_elements = list(filter(lambda x: x.endswith(".npy"),
                                   elements_in_sf))
        
        if "handCorrection.tif" in tif_elements:
            element_tif = os.path.join(args.folder, sf, "handCorrection.tif")
            segmentations[sf] = element_tif
        elif "handCorrection.npy" in npy_elements:
            element_npy = os.path.join(args.folder, sf, "handCorrection.npy")
            segmentations[sf] = element_npy
        elif len(tif_elements) == 1:
            segmentations[sf] = os.path.join(args.folder,
                                             sf,
                                             tif_elements[0])
        elif len(npy_elements) == 1:
            segmentations[sf] = os.path.join(args.folder,
                                             sf,
                                             npy_elements[0])
        else:
            print(f"No suitable or too many segmentations found in {sf}. Skipping.")

    for microscopy_name, segmentation_path in segmentations.items():
        save_subfolder = os.path.join(save_folder, microscopy_name)
        os.makedirs(save_subfolder, exist_ok=True)
        out_path = os.path.join(save_subfolder, os.path.basename(segmentation_path))

        # Cargar (una sola vez)
        if segmentation_path.endswith(".npy"):
            data = np.load(segmentation_path, allow_pickle=True).item()
            arr = data["masks"]
        else:
            data = None
            arr = cv2.imread(segmentation_path, cv2.IMREAD_UNCHANGED)
            if arr is None:
                print(f"No se pudo leer {segmentation_path}. Skipping.")
                continue

        # Make analysis if requested
        if args.analyse:
            if segmentation_path.endswith(".npy"):
                im_segment = np.load(segmentation_path,
                                     allow_pickle=True).item()
                masks = im_segment["masks"]
                if masks.ndim != 3:
                    print(f"Segmentation in {microscopy_name} does not have 3 dimensions. Skipping analysis.")
                    continue
                num_cells = masks.shape[0]
                if num_cells == 0:
                    print(f"No cells detected in {microscopy_name}.")
                    continue
            elif segmentation_path.endswith(".tif"):
                with Image.open(segmentation_path) as im_segment_open:
                    masks = np.array(im_segment_open)
                    if masks.ndim != 2:
                        print(f"Segmentation in {microscopy_name} does not have 2 dimensions. Skipping analysis.")
                        continue
                    unique_labels = np.unique(masks)
                    num_cells = len(unique_labels) - (1 if 0 in unique_labels else 0)
                    if num_cells == 0:
                        print(f"No cells detected in {microscopy_name}.")
                        continue
        # Make modifications if requested
        print(arr[0:10, 0:10])
        if args.border:
            axes = (1, 2) if segmentation_path.endswith(".npy") else (0, 1)
            arr = add_border(arr, args.border, axes)

        # Save modified segmentation
        
        if segmentation_path.endswith(".npy"):
            data["masks"] = arr
            np.save(out_path, data)
        else:
            cv2.imwrite(out_path, arr)
