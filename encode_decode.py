import argparse
from math import log2, prod
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter, time_ns

import numpy as np
import pandas as pd
import qiskit.qasm2
from PIL import Image

if __package__:
    from .aqce_model import AQCE
    from .data_loading import load_data_folder, load_data_medmnist, load_image, parse_medmnist_dataset_name
    from .decoding import rebuild_image_from_qasm
else:
    from aqce_model import AQCE
    from data_loading import load_data_folder, load_data_medmnist, load_image, parse_medmnist_dataset_name
    from decoding import rebuild_image_from_qasm


def split_np_img_in_blocks(imgdata, n, *, spatial_ndim=2):
    """Split the trailing spatial axes into equal blocks in row-major grid order.

    The block index follows the leading axes and has length n ** spatial_ndim.
    """
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError('n must be a positive integer')
    if spatial_ndim not in (2, 3) or imgdata.ndim < spatial_ndim:
        raise ValueError('Expected two or three spatial dimensions in imgdata')

    leading_shape = imgdata.shape[:-spatial_ndim]
    spatial_shape = imgdata.shape[-spatial_ndim:]
    if any(length % n for length in spatial_shape):
        raise ValueError('All spatial dimensions must be divisible by the number of patches per axis')

    block_shape = tuple(length // n for length in spatial_shape)
    interleaved_shape = tuple(axis for length in block_shape for axis in (n, length))
    blocks = imgdata.reshape(*leading_shape, *interleaved_shape)
    # Move grid coordinates ahead of the axes within each block.
    blocks = np.moveaxis(blocks, range(-2 * spatial_ndim, 0, 2), range(-2 * spatial_ndim, -spatial_ndim))
    return blocks.reshape(*leading_shape, n ** spatial_ndim, *block_shape)


def write_img(imgdata, out_path):
    """Save a channel-first grayscale or RGB image, or a 2D grayscale array."""
    # Convert to the grayscale or channel-last layout Pillow expects.
    if imgdata.ndim == 3 and imgdata.shape[0] == 1:
        imgdata = imgdata[0]
    elif imgdata.ndim == 3 and imgdata.shape[0] == 3:
        imgdata = np.moveaxis(imgdata, 0, -1)
    elif imgdata.ndim != 2:
        raise ValueError('Expected image shape (H, W), (1, H, W), or (3, H, W)')
    # Scale normalized floats to bytes and clip integer pixels to the byte range.
    if np.issubdtype(imgdata.dtype, np.floating):
        imgdata = np.rint(np.clip(imgdata, 0, 1) * 255)
    else:
        imgdata = np.clip(imgdata, 0, 255)
    Image.fromarray(imgdata.astype(np.uint8)).save(out_path)


def _encode_decode_pixels(original, qasm_path, encoding, M_max, N, *, reordering='hierarchical'):
    spatial_shape = original.shape[1:]
    dim = '3d' if len(spatial_shape) == 3 else '2d'
    M_0 = int(log2(prod(spatial_shape)))
    aqce_params = {"M_0": M_0, "M_delta": M_0 // 2, "M_max": M_max, "N": N}
    params = {'aqce_params': aqce_params}

    # Time circuit construction on normalized pixels.
    encoding_start = perf_counter()
    circuit, overlap = AQCE().build_circuits_v2(
        original / 255., params=params, return_overlap=True,
        encoding=encoding, reordering=reordering,
    )
    encoding_runtime_s = perf_counter() - encoding_start
    qasm_path.parent.mkdir(parents=True, exist_ok=True)
    qiskit.qasm2.dump(circuit, qasm_path)

    # Reconstruct from the exported QASM and restore the input shape.
    decoded, _ = rebuild_image_from_qasm(
        qasm_path, qasm_version=2, imgres=spatial_shape[0], encoding=encoding, dim=dim, indexing=reordering,
    )
    return decoded.reshape(original.shape), float(abs(overlap)**2), encoding_runtime_s


def _save_decoded_img(original, decoded, out_decoded_img_path, fidelity):
    # Log the original and reconstructed pixel statistics for comparison.
    print('original')
    #print(original)
    print(f'{np.min(original)} | {np.max(original)} | {np.sum(original)} | {np.mean(original)}')
    print('decoded')
    #print(decoded)
    print(f'{np.min(decoded)} | {np.max(decoded)} | {np.sum(decoded)} | {np.mean(decoded)}')
    decoded_path = Path(out_decoded_img_path)
    decoded_path.parent.mkdir(parents=True, exist_ok=True)
    if decoded.ndim == 4:
        np.save(decoded_path, decoded[0], allow_pickle=False)
    else:
        write_img(decoded / 255., decoded_path)
    # Calculate MSE on normalized pixels and density on the original image.
    mse = float(np.mean((original / 255. - decoded / 255.)**2))
    density_raw = np.count_nonzero(original) / original.size
    return fidelity, mse, density_raw


def encode_decode_img(
    img_path, out_qasm_file_path, out_decoded_img_path, encoding='amplitude', M_max=20, N=20, *, reordering='hierarchical',
):
    """Encode and reconstruct an image and return fidelity, MSE, raw density, and encoding time in seconds."""
    original, encoding = load_image(img_path, encoding)
    return _encode_decode_image_pixels(
        original, img_path, out_qasm_file_path, out_decoded_img_path, encoding, M_max, N,
        reordering=reordering,
    )


def _encode_decode_image_pixels(original, image_path, qasm_path, decoded_path, encoding, M_max, N, *, reordering):
    """Validate a whole image, encode it, and save the reconstruction metrics."""
    if any(length < 2 for length in original.shape[1:]):
        raise ValueError(f'AQCE requires at least two pixels or voxels per spatial axis: {image_path}')
    if encoding == 'amplitude' and not np.any(original):
        raise ValueError(f'Amplitude encoding requires at least one nonzero pixel: {image_path}')
    decoded, fidelity, encoding_runtime_s = _encode_decode_pixels(
        original, Path(qasm_path), encoding, M_max, N, reordering=reordering,
    )
    metrics = _save_decoded_img(original, decoded, decoded_path, fidelity)
    return (*metrics, encoding_runtime_s)


def _encode_decode_patches(original, qasm_path, decoded_path, n, encoding, M_max, N, *, reordering):
    """Encode a square or cubic patch grid and reassemble the decoded blocks."""
    spatial_ndim = original.ndim - 1
    blocks = split_np_img_in_blocks(original, n, spatial_ndim=spatial_ndim)
    channels, block_count, *block_shape = blocks.shape
    if min(block_shape) < 2:
        minimum_shape = '×'.join('2' for _ in block_shape)
        raise ValueError(f'AQCE requires patches of at least {minimum_shape} for a nonzero gate increment')

    qasm_path = Path(qasm_path)
    decoded_blocks = np.empty_like(blocks, dtype=float)
    fidelities = []
    encoding_runtime_s = 0.0
    grid_shape = (n,) * spatial_ndim
    axis_labels = 'drc' if spatial_ndim == 3 else 'rc'
    for index in range(block_count):
        coordinates = np.unravel_index(index, grid_shape)
        location = ''.join(f'_{axis}{coordinate}' for axis, coordinate in zip(axis_labels, coordinates))
        block_path = qasm_path.with_name(f'{qasm_path.stem}{location}{qasm_path.suffix}')
        decoded, fidelity, patch_runtime_s = _encode_decode_pixels(
            blocks[:, index], block_path, encoding, M_max, N, reordering=reordering,
        )
        decoded_blocks[:, index] = decoded
        fidelities.append(fidelity)
        encoding_runtime_s += patch_runtime_s

    # Reverse the block layout to reassemble the full image in row-major order.
    grid = decoded_blocks.reshape(channels, *grid_shape, *block_shape)
    grid = np.moveaxis(grid, range(-2 * spatial_ndim, -spatial_ndim), range(-2 * spatial_ndim, 0, 2))
    decoded = grid.reshape(original.shape)
    metrics = _save_decoded_img(original, decoded, decoded_path, float(np.mean(fidelities)))
    return (*metrics, encoding_runtime_s)


def _write_results_csv(results, out_res_csv):
    dataframe = pd.DataFrame(
        results, columns=['image_path', 'fidelity', 'mse', 'density', 'density_raw', 'encoding_runtime_s'],
    )
    # Replace the previous results only after the new CSV has been fully written.
    temp_file = NamedTemporaryFile(
        mode='w', encoding='utf-8', newline='', dir=out_res_csv.parent,
        prefix=f'.{out_res_csv.name}.', suffix='.tmp', delete=False,
    )
    temp_path = Path(temp_file.name)
    try:
        with temp_file:
            dataframe.to_csv(temp_file, index=False)
        temp_path.replace(out_res_csv)
    finally:
        temp_path.unlink(missing_ok=True)
    return dataframe


def encode_decode_data(
    data, out_qasm_folder, out_imgs_folder, out_res_csv, M_max=20, N=20, *, n_patches=None, reordering='hierarchical',
):
    """Encode images or volumes and save cumulative metrics after each completed sample."""
    out_qasm_folder = Path(out_qasm_folder)
    out_imgs_folder = Path(out_imgs_folder)
    out_res_csv = Path(out_res_csv)
    out_res_csv.parent.mkdir(parents=True, exist_ok=True)
    results = []
    dataframe = None
    # Mirror each input path for both outputs and record one row per image.
    for original, relative_path, encoding, density in data:
        qasm_path = out_qasm_folder / relative_path.with_suffix('.qasm')
        decoded_path = out_imgs_folder / relative_path
        if n_patches is None:
            metrics = _encode_decode_image_pixels(
                original, relative_path, qasm_path, decoded_path, encoding, M_max, N, reordering=reordering,
            )
        else:
            metrics = _encode_decode_patches(
                original, qasm_path, decoded_path, n_patches, encoding, M_max, N, reordering=reordering,
            )
        fidelity, mse, density_raw, encoding_runtime_s = metrics
        results.append((relative_path.as_posix(), fidelity, mse, density, density_raw, encoding_runtime_s))
        dataframe = _write_results_csv(results, out_res_csv)
    if dataframe is None:
        dataframe = _write_results_csv(results, out_res_csv)
    return dataframe


def parse_args():
    parser = argparse.ArgumentParser(description='Encode PNG images or 2D and 3D MedMNIST samples as AQCE circuits.')
    parser.add_argument('data_type', choices=('folder', 'medmnist'), help='Input image source')
    parser.add_argument('data_folder', help='PNG folder, MedMNIST cache folder, or MedMNIST NPZ archive')
    parser.add_argument('out_folder', help='Output folder for the results CSV, qasm, and decoded_imgs')
    parser.add_argument(
        '--dataset_name',
        help='MedMNIST dataset with an optional resolution suffix (e.g. organsmnist-16 or fracturemnist3d-32). '
             'Use a power of two from 2 to 128 for 2D or 2 to 64 for 3D. Default resolution: 32.',
    )
    parser.add_argument('--partition', choices=('train', 'test', 'val'), default='train',
                        help='MedMNIST partition to encode (default: train)')
    parser.add_argument(
        '--encoding', choices=('amplitude', 'frqi'), default='amplitude',
        help='Image encoding family (default: amplitude)',
    )
    parser.add_argument(
        '--reordering', choices=('hierarchical', 'linear'), default='hierarchical',
        help='Pixel order for encoding and decoding (default: hierarchical)',
    )
    parser.add_argument('--M_max', type=int, default=20, help='AQCE maximum gate count (default: 20)')
    parser.add_argument('--N', type=int, default=20, help='AQCE sweeps per iteration (default: 20)')
    parser.add_argument('--n_patches', type=int, help='Number of patches per image axis (default: encode whole images)')
    parser.add_argument('--ind_start', type=int, default=0, help='Index of the first sample to encode (default: 0)')
    parser.add_argument('--n_samples', type=int, help='Number of samples to encode from --ind_start (default: all remaining)')
    args = parser.parse_args()
    if args.n_patches is not None and args.n_patches < 1:
        parser.error('--n_patches must be a positive integer')
    if args.n_samples is not None and args.n_samples < 0:
        parser.error('--n_samples must be a non-negative integer')
    if args.data_type == 'medmnist':
        if args.dataset_name is None:
            parser.error('--dataset_name is required for medmnist')
        try:
            parse_medmnist_dataset_name(args.dataset_name)
        except ValueError as exc:
            parser.error(str(exc))
    return args


def prepare_results_csv(args, out_folder):
    """Reserve a unique CSV path so repeated runs do not overwrite one another."""
    results_folder = Path(out_folder)
    results_folder.mkdir(parents=True, exist_ok=True)
    stem = f'results_{args.encoding}_N{args.N}_M_max{args.M_max}_{time_ns()}'
    out_res_csv = results_folder / f'{stem}.csv'
    suffix = 0
    while True:
        try:
            out_res_csv.touch(exist_ok=False)
            return out_res_csv
        except FileExistsError:
            suffix += 1
            out_res_csv = results_folder / f'{stem}_{suffix}.csv'


def main():
    args = parse_args()
    # Both loaders return the same image records for the encoding pipeline.
    if args.data_type == 'medmnist':
        data = load_data_medmnist(args.data_folder, args.dataset_name, args.encoding, partition=args.partition)
    else:
        data = load_data_folder(args.data_folder, args.encoding)
    stop = None if args.n_samples is None else args.ind_start + args.n_samples
    out_folder = Path(args.out_folder)
    out_res_csv = prepare_results_csv(args, out_folder)
    encode_decode_data(
        data[args.ind_start:stop], out_folder / 'qasm', out_folder / 'decoded_imgs', out_res_csv, M_max=args.M_max, N=args.N,
        n_patches=args.n_patches, reordering=args.reordering,
    )


if __name__ == '__main__':
    main()
