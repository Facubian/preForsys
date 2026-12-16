if __name__ == '__main__':
    import importlib.metadata
    #import forsys as fs
    import argparse
    import os
    import numpy as np
    from PIL import Image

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
    
    parser.add_argument("-f", "--folder", type=str,
                        help="Path to the folder containing the input images.")

    parser.add_argument("-sf", "--save_folder", type=str,
                        help="Path to the output folder. Defaults to a copy of  \
                        the input folder with a '_fixed' suffix.",
                        default=None)
    
    parser.add_argument("-a", "--analyse", action="store_true",
                        help="Analyse all input images to identify issues in segmentations")
    
    parser.add_argument("-b", "--border", type=positive_int,
                        help="Add a border of the specified number of pixels to the images. Default is 2.",
                        default=2)
    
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
    save_folder = ""
    if args.save_folder is not None:
        if not os.path.exists(args.save_folder):
            save_folder = args.save_folder
            os.makedirs(save_folder, exist_ok=True)
            print("Saving outputs at:", save_folder)

    else:
        save_folder = args.folder + "_fixed"
        os.makedirs(save_folder, exist_ok=True)
        print("Output folder created:", save_folder)


    # find microscopies
    elements_in_folder = os.listdir(args.folder)
    sub_folders = filter(lambda x: os.path.isdir(os.path.join(args.folder,
                                                              x)),
                         elements_in_folder)
    sub_folders = sorted(list(sub_folders))

    segmentations = {}
    problematic_folders={}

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
            problematic_folders[sf] = "No suitable or too many segmentations"

    frames = {}
    time = 0
    image_sizes = []
    original_images = []

    for microscopy_name, segmentation_file in segmentations.items():
        microscopy_path = os.path.join(args.folder, f"{microscopy_name}.tif")
        if os.path.exists(microscopy_path):
            im_ori_fp = Image.open(microscopy_path).convert("L")
            image_sizes.append(im_ori_fp.size)
            im_ori = np.array(im_ori_fp)
            original_images.append(im_ori)
            im_ori_fp.close()
        else:
            if segmentation_file.endswith(".npy"):
                im_for_size = np.load(segmentation_file,
                                      allow_pickle=True).item()
                shaper = im_for_size["masks"].shape
                image_sizes.append(shaper[::-1])
            elif segmentation_file.endswith(".tif"):
                with Image.open(segmentation_file) as im_segment_open:
                    image_sizes.append(im_segment_open.size)
            else:
                print(f"Unsupported file format in {microscopy_name}.")

        # HAcer analisis si hay problema en la segmentacion
        if args.analyse:
            if segmentation_file.endswith(".npy"):
                im_segment = np.load(segmentation_file,
                                     allow_pickle=True).item()
                masks = im_segment["masks"]
                if masks.ndim != 3:
                    print(f"Segmentation in {microscopy_name} does not have 3 dimensions. Skipping analysis.")
                    problematic_folders[microscopy_name] = "Segmentation does not have 3 dimensions"
                    continue
                num_cells = masks.shape[0]
                if num_cells == 0:
                    print(f"No cells detected in {microscopy_name}.")
                    problematic_folders[microscopy_name] = "No cells detected"
                    continue
            elif segmentation_file.endswith(".tif"):
                with Image.open(segmentation_file) as im_segment_open:
                    masks = np.array(im_segment_open)
                    if masks.ndim != 2:
                        print(f"Segmentation in {microscopy_name} does not have 2 dimensions. Skipping analysis.")
                        problematic_folders[microscopy_name] = "Segmentation does not have 2 dimensions"
                        continue
                    unique_labels = np.unique(masks)
                    num_cells = len(unique_labels) - (1 if 0 in unique_labels else 0)
                    if num_cells == 0:
                        print(f"No cells detected in {microscopy_name}.")
                        problematic_folders[microscopy_name] = "No cells detected"
                        continue