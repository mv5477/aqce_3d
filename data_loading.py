import re
from pathlib import Path

import numpy as np
from PIL import Image


# Pixel arrays can have different sizes and channel counts within a folder.
_IMAGE_DTYPE = np.dtype([
    ('pixels', object), ('image_path', object), ('encoding', object), ('density', object),
])
_DENSITY_PATTERN = re.compile(r'density_((?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)')


def _resize_spatial(pixels, target_res, spatial_ndim):
    """Downsample the trailing spatial axes by averaging disjoint blocks."""
    spatial_shape = pixels.shape[-spatial_ndim:]
    if target_res < 1 or any(length % target_res for length in spatial_shape):
        raise ValueError('Target resolution must divide every spatial dimension')
    shape = tuple(axis for length in spatial_shape for axis in (target_res, length // target_res))
    return pixels.reshape(*pixels.shape[:-spatial_ndim], *shape).mean(
        axis=tuple(range(-1, -2 * spatial_ndim, -2)),
    )


def resize_3d(x, target_res):
    return _resize_spatial(x, target_res, spatial_ndim=3)


def _validate_encoding(encoding):
    if encoding not in ('amplitude', 'frqi'):
        raise ValueError("encoding must be 'amplitude' or 'frqi'")


def _image_pixels(image):
    grayscale = image.mode in ('1', 'L', 'LA', 'I', 'F') or image.mode.startswith('I;16')
    pixels = np.asarray(image.convert('L' if grayscale else 'RGB'))
    return pixels[None, ...] if grayscale else np.moveaxis(pixels, -1, 0)


def load_image(img_path, encoding='amplitude'):
    """Load one image as channel-first pixels and return its encoding."""
    _validate_encoding(encoding)
    with Image.open(img_path) as image:
        pixels = _image_pixels(image)
    height, width = pixels.shape[-2:]
    if height != width or height & (height - 1):
        raise ValueError(f'AQCE requires a square power-of-two image: {img_path}')
    return pixels, encoding


def _folder_density(path):
    for parent in path.absolute().parents:
        match = _DENSITY_PATTERN.fullmatch(parent.name)
        if match:
            return float(match[1])
    return 'N/A'


def list_png_images(data_folder):
    return sorted(path for path in Path(data_folder).rglob('*') if path.suffix.lower() == '.png' and path.is_file())


def load_data_folder(data_folder, encoding='amplitude'):
    """Return a structured NumPy array of pixels, relative paths, encodings, and densities for nested PNGs."""
    data_folder = Path(data_folder)
    paths = list_png_images(data_folder)
    data = np.empty(len(paths), dtype=_IMAGE_DTYPE)
    for index, path in enumerate(paths):
        pixels, image_encoding = load_image(path, encoding)
        data[index] = pixels, path.relative_to(data_folder), image_encoding, _folder_density(path)
    return data


def _load_medmnist_partition(data_folder, dataset, size, partition):
    images_key = f'{partition}_images'
    if data_folder.is_file() and data_folder.suffix.lower() == '.npz':
        with np.load(data_folder) as archive:
            return archive[images_key]

    import medmnist

    dataset_class = getattr(medmnist, medmnist.INFO[dataset]['python_class'])
    archive_name = f'{dataset}_{size}.npz'
    legacy_archive = data_folder / f'{dataset}_{size}_train.npz'
    if legacy_archive.is_file():
        with np.load(legacy_archive) as archive:
            if images_key in archive.files:
                return archive[images_key]

    root = data_folder
    train_root = data_folder / 'train'
    if not (root / archive_name).is_file() and (train_root / archive_name).is_file():
        root = train_root
    root.mkdir(parents=True, exist_ok=True)
    return dataset_class(
        split=partition, root=str(root), size=size, download=not (root / archive_name).is_file(),
    ).imgs


def medmnist_dataset_flag(dataset_name):
    """Resolve a full dataset name or a short name to a MedMNIST flag."""
    from medmnist import INFO

    name = dataset_name.lower()
    for flag in (name, f'{name}mnist', f'{name}mnist3d'):
        if flag in INFO:
            return flag
    raise ValueError(f'Unknown MedMNIST dataset {dataset_name!r}. Choose from {", ".join(sorted(INFO))}.')


def parse_medmnist_dataset_name(dataset_name):
    """Resolve a MedMNIST flag and an optional power-of-two resolution suffix."""
    name, separator, size_text = dataset_name.partition('-')
    dataset = medmnist_dataset_flag(name)
    if not separator:
        return dataset, None

    max_size = 64 if dataset.endswith('mnist3d') else 128
    size = int(size_text) if size_text.isdecimal() else 0
    if not 2 <= size <= max_size or size & (size - 1):
        raise ValueError(f'MedMNIST resolution must be a power of two from 2 to {max_size}: {dataset_name!r}')
    return dataset, size


def load_data_medmnist(data_folder, dataset_name, encoding='amplitude', *, partition='train'):
    """Return channel-first samples from one MedMNIST partition at the requested resolution."""
    _validate_encoding(encoding)
    if partition not in ('train', 'test', 'val'):
        raise ValueError("partition must be 'train', 'test', or 'val'")
    dataset, requested_res = parse_medmnist_dataset_name(dataset_name)
    is_volume = dataset.endswith('mnist3d')
    target_res = 32 if requested_res is None else requested_res
    source_res = max(64, target_res)
    spatial_ndim = 3 if is_volume else 2
    images = _load_medmnist_partition(Path(data_folder), dataset, size=source_res, partition=partition)
    if images.shape[1:1 + spatial_ndim] != (source_res,) * spatial_ndim:
        raise ValueError(f'Expected {source_res}-pixel spatial axes in the MedMNIST archive for {dataset}')
    data = np.empty(len(images), dtype=_IMAGE_DTYPE)
    partition_path = Path(dataset if requested_res is None else f'{dataset}-{target_res}') / partition
    suffix = '.npy' if is_volume else '.png'
    for index, image in enumerate(images):
        pixels = image[None, ...] if is_volume else _image_pixels(Image.fromarray(image))
        if target_res < source_res:
            pixels = _resize_spatial(pixels, target_res, spatial_ndim)
        data[index] = pixels, partition_path / f'{index}{suffix}', encoding, 'N/A'
    return data
