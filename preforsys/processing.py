from tqdm import tqdm
import numpy as np

def add_border(img, pixels, spatial_axes=(0, 1), value=0):
    pad = [(0, 0)] * img.ndim
    for axis in spatial_axes:
        pad[axis] = (pixels, pixels)
    return np.pad(img, pad, mode="constant", constant_values=value)



# ------------------------------------------------------------------------------
# import numpy as np
# import tifffile
# from collections import Counter
# from scipy import ndimage as ndi
# from skimage.morphology import disk

# def label_cells(skeleton, max_ratio=0.15, min_area=20):
#     labels, _ = ndi.label(skeleton == 0)
#     areas = np.bincount(labels.ravel())

#     bad = (areas > labels.size * max_ratio) | (areas < min_area)
#     bad[0] = True                                    # 0 = membrana
#     edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
#     bad[np.unique(edge)] = True                      # toca el borde

#     keep = ~bad
#     remap = np.cumsum(keep) * keep                   # renumera 1..N, descartadas = 0
#     return remap[labels].astype(np.int32), int(keep.sum())


# def membrane_thickness(skeleton):
#     d = ndi.distance_transform_edt(skeleton)
#     d = d[d > 0]
#     return 2 * np.percentile(d, 90) if d.size else 0


# def find_clusters(labels, n_cells, thickness):
#     r = max(1, int(np.ceil(thickness / 2)))
#     mask = ndi.binary_dilation(labels > 0, structure=disk(r))   # cierra las membranas
#     islands, n_clusters = ndi.label(mask)

#     ids = np.arange(1, n_cells + 1)
#     cluster_of = dict(zip(ids, ndi.maximum(islands, labels, ids).astype(int)))
#     return cluster_of, n_clusters


# def analizar_imagen(skeleton):
#     labels, n_cells = label_cells(skeleton)
#     if n_cells == 0:
#         print(f"{path}: no se detectaron células.")
#         return labels, {}, None, 0

#     grosor = membrane_thickness(skeleton)
#     cluster_of, n_clusters = find_clusters(labels, n_cells, grosor)

#     sizes = Counter(cluster_of.values())
#     principal = max(sizes, key=sizes.get)

#     print(f"{path}: {n_cells} células en {n_clusters} clusters "
#           f"(principal: #{principal}, {sizes[principal]} células, grosor {grosor:.1f} px)")
#     return labels, cluster_of, principal, grosor