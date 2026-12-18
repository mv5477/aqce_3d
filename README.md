# aqce_3d

## Setup

From the project directory, create and activate a virtual environment.

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

## Usage

```bash
# Encode a folder of square, power-of-two PNGs with the defaults.
python encode_decode.py folder data/images results/png

# Use linear pixel order and two patches per axis with the default FRQI encoding.
python encode_decode.py folder data/images results/frqi --reordering linear --n_patches 2

# Encode 10 MedMNIST training volumes starting at zero-based index 20.
python encode_decode.py medmnist data/medmnist results/volumes --dataset_name fracturemnist3d-32 \
  --ind_start 20 --n_samples 10 --N 10 --M_max 20
```

The defaults are FRQI encoding, hierarchical pixel order, and whole-image encoding. Pass `--encoding amplitude` to select amplitude encoding. `--N` sets the number of AQCE sweeps per iteration, and `--M_max` sets the target gate budget.

MedMNIST archives are downloaded to the cache as needed. You can also pass a local `.npz` archive in place of the cache folder. Resolution suffixes select a power of two from 2 to 128 for 2D or 2 to 64 for 3D. The default is 32.

Use `--partition test` or `--partition val` to select a MedMNIST split. The default is `train`.

Each run writes circuits to `qasm/`, reconstructions to `decoded_imgs/`, and a results CSV in the output folder. Run `python encode_decode.py --help` for all options.
