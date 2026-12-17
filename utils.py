import os
import copy
import csv
import json
import re
from pathlib import Path
from shlex import join, quote
from zipfile import ZipFile

import numpy as np
import matplotlib as plt

if __package__:
    from .data_loading import list_png_images, parse_medmnist_dataset_name
    from .encode_decode import encode_decode_img
else:
    from data_loading import list_png_images, parse_medmnist_dataset_name
    from encode_decode import encode_decode_img


def pre_download_mnist(data_folder):
    """Download the native MedMNIST archives needed by AQCE into data_folder."""
    # Add dataset names here, for example 'dermamnist-64' or 'fracturemnist3d-32'.
    datasets = []
    for ds2d in ['organsmnist','dermamnist']:
        for res in [64,128]:
            datasets.append(f'{ds2d}-{res}')
    for ds3d in ['fracturemnist3d','organmnist3d']:
        for res in [64]:
            datasets.append(f'{ds3d}-{res}')
    if not datasets:
        return

    from medmnist import INFO
    from torchvision.datasets.utils import download_url

    root = Path(data_folder).expanduser()
    for dataset_name in datasets:
        dataset, requested_res = parse_medmnist_dataset_name(dataset_name)
        source_res = max(64, requested_res or 64)
        info = INFO[dataset]
        download_url(
            url=info[f'url_{source_res}'], root=str(root),
            filename=f'{dataset}_{source_res}.npz', md5=info[f'MD5_{source_res}'],
        )


def write_3d_img(img, outfile):
    n = img.shape[0]
    voxelarray = np.zeros((img.shape),dtype=bool)
    colors = np.zeros((*(img.shape),4),dtype=np.float32)
    colors[:,:,:,3] = 0.3
    print(f'{voxelarray.shape} | {colors.shape}')
    nnz = 0
    for i in range(n):
        for j in range(n):
            for k in range(n):
                val = img[i,j,k]
                if val>0:
                    voxelarray[i,j,k] = True
                    colors[i,j,k,:3] = val
                    nnz += 1
    print(f'nnz = {nnz}')
    #colors = colors.reshape(-1,3)
    #print(colors)
    ax = plt.figure().add_subplot(projection='3d')
    ax.voxels(voxelarray, facecolors=colors)#, edgecolor='white')
    plt.savefig(outfile)

def test():
    basedir = '/mnt/c/Users/Max/Documents/projects/qfa/density'
    ds = 'organs'
    img_path = os.path.join(basedir,f'{ds}_0_32.png')
    out_qasm = os.path.join(basedir,f'{ds}_0_32.qasm')
    out_img = os.path.join(basedir,f'{ds}_0_32_dec.png')
    fid, mse, _, _ = encode_decode_img(img_path, out_qasm, out_img, encoding='frqi')
    print(f'{fid} | {mse}')
    fid, mse, _, _ = encode_decode_img(img_path, out_qasm, out_img, encoding='amplitude')
    print(f'{fid} | {mse}')
    fid, mse, _, _ = encode_decode_img(img_path, out_qasm, out_img, encoding='frqi', reordering='linear')
    print(f'{fid} | {mse}')


def export_labels(medmnist_ds, out_folder):
    """Write one sample,label CSV per MedMNIST partition, using zero-based sample indices.

    Files are named <dataset>_<partition>_labels.csv. Multi-label targets are
    stored as JSON arrays in the label column.
    """
    dataset, _ = parse_medmnist_dataset_name(medmnist_ds)
    data_folder = Path(__file__).resolve().parent / 'data'
    archive_path = data_folder / f'{dataset}.npz'
    if not archive_path.is_file():
        from medmnist import INFO
        from torchvision.datasets.utils import download_url

        info = INFO[dataset]
        download_url(info['url'], root=str(data_folder), filename=archive_path.name, md5=info['MD5'])

    out_folder = Path(out_folder).expanduser()
    out_folder.mkdir(parents=True, exist_ok=True)
    with np.load(archive_path) as archive:
        for partition in ('train', 'val', 'test'):
            labels = archive[f'{partition}_labels']
            if labels.ndim == 1 or labels.shape[1] == 1:
                values = labels.ravel().tolist()
            else:
                values = map(json.dumps, labels.tolist())

            out_path = out_folder / f'{dataset}_{partition}_labels.csv'
            with out_path.open('w', newline='', encoding='utf-8') as output:
                writer = csv.writer(output)
                writer.writerow(('sample', 'label'))
                writer.writerows(enumerate(values))

def export_labels_wrapper():
    outfolder = '/mnt/c/Users/Max/Documents/projects/qfa/density/medmnist_labels'
    dss = ['organsmnist','dermamnist','fracturemnist3d','organmnist3d']
    for ds in dss:
        export_labels(ds, outfolder)


def write_scripts():
    basedir = '/home/hps1/q0000053/projects/aqce'
    data_dirs = [os.path.join(basedir,'data','sparse_2d','organs_32'),os.path.join(basedir,'data','sparse_2d','derma_32')]
    ns = [20,50]
    batch_lines = []
    for data_dir in data_dirs:
        out_folder = data_dir.replace('data', 'out')
        encs = ['frqi','amplitude']
        ds = 'organs'
        if 'derma' in data_dir:
            encs = ['frqi']
            ds = 'derma'
        for enc in encs:
            for n in ns:
                outfile = os.path.join(basedir,'scripts',f'aqce_density_v1_{ds}_{enc}_n{n}.sh')
                batch_lines.append(f'sbatch {outfile}\n')
                with open(outfile, 'w') as f:
                    f.writelines([
                        '#!/usr/bin/env bash\n',
                        '#SBATCH --job-name=qufa_run\n',
                        '#SBATCH --account=qc-prj-nedo01\n',
                        '#SBATCH --gres=gpu:1\n',
                        '#SBATCH --time=1-00:00:00\n',
                        '#SBATCH --output=%x_%j.log\n',
                        f'cd {basedir}\n',
                        '. venv/bin/activate\n',
                        f'python encode_decode.py folder {data_dir} {out_folder} --encoding {enc} --N {n}\n',
                    ])
    with open(os.path.join(basedir,'scripts','batch.sh'), 'w') as wf:
        wf.writelines(batch_lines)

def write_scripts_v2():
    basedir = '/home/hps1/q0000053/projects/aqce_v2'
    data_dirs = [os.path.join(basedir,'data','sparse_2d','organs_32_50'),os.path.join(basedir,'data','sparse_2d','derma_32_50')]
    ns = [50]
    reords = ['hierarchical','linear']
    n_patches = [1,2,4]
    batch_lines = []
    for data_dir in data_dirs:
        #out_folder = data_dir.replace('data', 'out')
        encs = ['frqi','amplitude']
        ds = 'organs'
        if 'derma' in data_dir:
            encs = ['frqi']
            ds = 'derma'
        for enc in encs:
            for n in ns:
                for reo in reords:
                    for npat in n_patches:
                        out_folder = os.path.join(basedir,'results',f'{ds}_{enc}_n{n}_{reo[:3]}_{npat}patches')
                        outfile = os.path.join(basedir,'scripts',f'aqce_density_v2_{ds}_{enc}_n{n}_{reo[:3]}_{npat}patches.sh')
                        batch_lines.append(f'sbatch {outfile}\n')
                        with open(outfile, 'w') as f:
                            f.writelines([
                                '#!/usr/bin/env bash\n',
                                '#SBATCH --job-name=aqce_run\n',
                                '#SBATCH --account=qc-prj-nedo01\n',
                                '#SBATCH --gres=gpu:1\n',
                                '#SBATCH --time=1-00:00:00\n',
                                '#SBATCH --output=%x_%j.log\n',
                                f'cd {basedir}\n'
                                '. venv/bin/activate\n',
                                f'python encode_decode.py folder {data_dir} {out_folder} --encoding {enc} --N {n} --reordering {reo} --n_patches {npat}\n',
                            ])
    with open(os.path.join(basedir,'scripts','batch.sh'), 'w') as wf:
        wf.writelines(batch_lines)

def write_scripts_3d():
    basedir = '/home/hps1/q0000053/projects/aqce_v2'
    mnist_datafolder = os.path.join(basedir,'data','medmnist')
    datasets = ['fracturemnist3d','organmnist3d']
    ns = [50]
    reords = ['hierarchical','linear']
    n_patches = [1,2,4]
    batch_lines = []
    for ds in datasets:
        #out_folder = data_dir.replace('data', 'out')
        encs = ['frqi','amplitude']
        for enc in encs:
            for n in ns:
                for reo in reords:
                    for npat in n_patches:
                        out_folder = os.path.join(basedir,'results',f'{ds}_{enc}_n{n}_{reo[:3]}_{npat}patches')
                        outfile = os.path.join(basedir,'scripts',f'aqce_density_v2_{ds}_{enc}_n{n}_{reo[:3]}_{npat}patches.sh')
                        batch_lines.append(f'sbatch {outfile}\n')
                        with open(outfile, 'w') as f:
                            f.writelines([
                                '#!/usr/bin/env bash\n',
                                '#SBATCH --job-name=aqce_run\n',
                                '#SBATCH --account=qc-prj-nedo01\n',
                                '#SBATCH --gres=gpu:1\n',
                                '#SBATCH --time=1-00:00:00\n',
                                '#SBATCH --output=%x_%j.log\n',
                                f'cd {basedir}\n'
                                '. venv/bin/activate\n',
                                f'python encode_decode.py medmnist {mnist_datafolder} {out_folder} --dataset_name {ds} --encoding {enc} --N {n} --reordering {reo} --n_patches {npat}\n',
                            ])
    with open(os.path.join(basedir,'scripts','batch_3d.sh'), 'w') as wf:
        wf.writelines(batch_lines)


def write_slurm_job_file(outfile, p):
    lines = [
            '#!/usr/bin/env bash\n',
            '#SBATCH --job-name=aqce_run\n',
            '#SBATCH --account=qc-prj-nedo01\n',
            '#SBATCH --gres=gpu:1\n',
            '#SBATCH --time=1-00:00:00\n',
            '#SBATCH --output=%x_%j.log\n',
            f'cd {quote(str(p["basedir"]))}\n'
            '. venv/bin/activate\n',
        ]
    data_type = 'medmnist' if p.get('ds') else 'folder'
    command = ['python', 'encode_decode.py', data_type, str(p['data_folder']), str(p['out_folder'])]
    options = {
        '--dataset_name': p.get('ds'), '--encoding': p.get('enc'), '--M_max': p.get('m'),
        '--N': p.get('n'), '--reordering': p.get('reo'), '--n_patches': p.get('npat'),
        '--n_samples': p.get('n_samples'), '--ind_start': p.get('ind_start'), '--partition': p.get('partition'),
        #'--n_samples': p.get('n_samples',100)
    }
    for option, value in options.items():
        if value is not None and value != '':
            command.extend((option, str(value)))
    lines.append(join(command) + '\n')
    with open(outfile, 'w') as f:
        f.writelines(lines)


def write_scripts_full_dataset(data_path, n_chunks, out_folder):
    """Write one Slurm job per contiguous chunk and return the script paths."""
    # Fill in these settings to override the project path, results folder, or CLI defaults.
    params = {'basedir': '', 'out_folder': '', 'enc': '', 'm': '', 'n': '', 'reo': '', 'npat': '', 'ds': ''}
    if not isinstance(n_chunks, (int, np.integer)) or n_chunks < 1:
        raise ValueError('n_chunks must be a positive integer')

    data_path = Path(data_path).expanduser().absolute()
    out_folder = Path(out_folder).expanduser().absolute()
    if data_path.is_dir():
        dataset_size = len(list_png_images(data_path))
        params.pop('ds')
    elif data_path.is_file() and data_path.suffix.lower() == '.npz':
        # Inspect the NumPy header to count training samples without loading the images.
        with ZipFile(data_path) as archive, archive.open('train_images.npy') as images:
            version = np.lib.format.read_magic(images)
            if version == (1, 0):
                shape, _, _ = np.lib.format.read_array_header_1_0(images)
            else:
                shape, _, _ = np.lib.format.read_array_header_2_0(images)
        dataset_size = shape[0]
        if not params['ds']:
            match = re.fullmatch(r'(.+)_(64|128)(?:_train)?', data_path.stem)
            if match is None:
                raise ValueError('Set ds for archives without a MedMNIST resolution in their filename')
            params['ds'] = '-'.join(match.groups())
        dataset, requested_res = parse_medmnist_dataset_name(params['ds'])
        spatial_ndim = 3 if dataset.endswith('mnist3d') else 2
        source_res = max(64, requested_res or 64)
        if shape[1:1 + spatial_ndim] != (source_res,) * spatial_ndim:
            raise ValueError(f'Archive size does not match the AQCE source resolution for {params["ds"]}')
    else:
        raise ValueError(f'Expected an image folder or a MedMNIST NPZ archive: {data_path}')

    params['basedir'] = params['basedir'] or Path(__file__).resolve().parent
    results_folder = out_folder / 'results'
    if data_path.is_dir() and results_folder.resolve().is_relative_to(data_path.resolve()):
        # Keep reconstructed PNGs outside the input tree scanned by every job.
        results_folder = data_path.with_name(f'{data_path.name}_results')
    params['out_folder'] = params['out_folder'] or results_folder
    params['data_folder'] = data_path
    out_folder.mkdir(parents=True, exist_ok=True)

    chunk_size, remainder = divmod(dataset_size, n_chunks)
    ind_start = 0
    scripts = []
    for index in range(n_chunks):
        n_samples = chunk_size + (index < remainder)
        outfile = out_folder / f'{data_path.stem}_chunk_{index + 1}.sh'
        write_slurm_job_file(outfile, {**params, 'ind_start': ind_start, 'n_samples': n_samples})
        scripts.append(outfile)
        ind_start += n_samples
    return scripts


def write_scripts_v3_ds():
    basedir = '/home/hps1/q0000053/projects/aqce_v3'
    mnist_datafolder = os.path.join(basedir,'data','medmnist')
    base_params = {'basedir': basedir, 'data_folder': mnist_datafolder}
    datasets = ['organsmnist','dermamnist','fracturemnist3d','organmnist3d']
    batch_lines = []
    for ds in datasets:
        # 1: core params
        ns = [20,50,100]
        ms = [20,50,100]
        encs = ['frqi']
        reords = ['linear']
        n_patches = [1]
        for enc in encs:
            for n in ns:
                for m in ms:
                    for reo in reords:
                        for npat in n_patches:
                            out_folder = os.path.join(basedir,'results',f'{ds}_{enc}_n{n}_m{m}_{reo[:3]}_{npat}patches')
                            outfile = os.path.join(basedir,'scripts',f'aqce_{ds}_{enc}_n{n}_m{m}_{reo[:3]}_{npat}patches.sh')
                            batch_lines.append(f'sbatch {outfile}\n')
                            p = copy.deepcopy(base_params)
                            p['out_folder'] = out_folder
                            p['enc'] = enc
                            p['reo'] = reo
                            p['m'] = m
                            p['n'] = n
                            p['npat'] = npat
                            p['ds'] = ds
                            write_slurm_job_file(outfile, p)
        # 2: pixel ordering and encoding
        ns = [50]
        ms = [50]
        encs = ['amplitude','frqi']
        reords = ['linear','hierarchical']
        n_patches = [1]
        for enc in encs:
            for n in ns:
                for m in ms:
                    for reo in reords:
                        for npat in n_patches:
                            out_folder = os.path.join(basedir,'results',f'{ds}_{enc}_n{n}_m{m}_{reo[:3]}_{npat}patches')
                            outfile = os.path.join(basedir,'scripts',f'aqce_{ds}_{enc}_n{n}_m{m}_{reo[:3]}_{npat}patches.sh')
                            batch_lines.append(f'sbatch {outfile}\n')
                            p = copy.deepcopy(base_params)
                            p['out_folder'] = out_folder
                            p['enc'] = enc
                            p['reo'] = reo
                            p['m'] = m
                            p['n'] = n
                            p['npat'] = npat
                            p['ds'] = ds
                            write_slurm_job_file(outfile, p)
        # 3: image patches
        ns = [50]
        ms = [50]
        encs = ['frqi']
        reords = ['linear']
        n_patches = [1,2,4]
        for enc in encs:
            for n in ns:
                for m in ms:
                    for reo in reords:
                        for npat in n_patches:
                            out_folder = os.path.join(basedir,'results',f'{ds}_{enc}_n{n}_m{m}_{reo[:3]}_{npat}patches')
                            outfile = os.path.join(basedir,'scripts',f'aqce_{ds}_{enc}_n{n}_m{m}_{reo[:3]}_{npat}patches.sh')
                            batch_lines.append(f'sbatch {outfile}\n')
                            p = copy.deepcopy(base_params)
                            p['out_folder'] = out_folder
                            p['enc'] = enc
                            p['reo'] = reo
                            p['m'] = m
                            p['n'] = n
                            p['npat'] = npat
                            p['ds'] = ds
                            write_slurm_job_file(outfile, p)
    # 4: image resolution
    datasets = []
    for ds2d in ['organsmnist','dermamnist']:
        for res in [16,32,64,128]:
            datasets.append(f'{ds2d}-{res}')
    for ds3d in ['fracturemnist3d','organmnist3d']:
        for res in [16,32,64]:
            datasets.append(f'{ds3d}-{res}')
    for ds in datasets:
        ns = [50]
        ms = [50]
        encs = ['frqi']
        reords = ['linear']
        n_patches = [1]
        for enc in encs:
            for n in ns:
                for m in ms:
                    for reo in reords:
                        for npat in n_patches:
                            out_folder = os.path.join(basedir,'results',f'{ds}_{enc}_n{n}_m{m}_{reo[:3]}_{npat}patches')
                            outfile = os.path.join(basedir,'scripts',f'aqce_{ds}_{enc}_n{n}_m{m}_{reo[:3]}_{npat}patches.sh')
                            batch_lines.append(f'sbatch {outfile}\n')
                            p = copy.deepcopy(base_params)
                            p['out_folder'] = out_folder
                            p['enc'] = enc
                            p['reo'] = reo
                            p['m'] = m
                            p['n'] = n
                            p['npat'] = npat
                            p['ds'] = ds
                            write_slurm_job_file(outfile, p)
    # remove duplicates
    print(f'number of jobs (before) = {len(batch_lines)}')
    batch_lines = list(set(batch_lines))
    print(f'number of jobs (after) = {len(batch_lines)}')
    with open(os.path.join(basedir,'scripts','batch_datasets.sh'), 'w') as wf:
        wf.writelines(batch_lines)


def write_scripts_v3_sp():
    basedir = '/home/hps1/q0000053/projects/aqce_v3'
    #mnist_datafolder = os.path.join(basedir,'data','medmnist')
    base_params = {'basedir': basedir}
    data_folders = ['organs_32_k20_nv10','derma_32_k20_nv10']
    denss = [.1,.2,.3,.4,.5,.6,.7,.8,.9,1.]
    batch_lines = []
    for dfold in data_folders:
        for dens in denss:
            ds = os.path.join(basedir,'data','sparse_2d',dfold,f'density_{dens}')
            #print(f'ds = {ds}')
            n = 50
            m = 50
            enc = 'frqi'
            reo = 'linear'
            npat = 1
            out_folder = os.path.join(basedir,'results',f'{dfold}_{dens}_{enc}_n{n}_m{m}_{reo[:3]}_{npat}patches')
            outfile = os.path.join(basedir,'scripts',f'aqce_{dfold}_{dens}_{enc}_n{n}_m{m}_{reo[:3]}_{npat}patches.sh')
            #print(f'outfile = {outfile}')
            batch_lines.append(f'sbatch {outfile}\n')
            p = copy.deepcopy(base_params)
            p['data_folder'] = ds
            p['out_folder'] = out_folder
            p['enc'] = enc
            p['reo'] = reo
            p['m'] = m
            p['n'] = n
            p['npat'] = npat
            write_slurm_job_file(outfile, p)
    # remove duplicates
    print(f'number of jobs (before) = {len(batch_lines)}')
    batch_lines = list(set(batch_lines))
    print(f'number of jobs (after) = {len(batch_lines)}')
    with open(os.path.join(basedir,'scripts','batch_sp.sh'), 'w') as wf:
        wf.writelines(batch_lines)


def write_scripts_v4_32():
    basedir = '/home/hps1/q0000053/projects/aqce_v4'
    mnist_datafolder = os.path.join(basedir,'data','medmnist')
    batch_lines = []
    parts = ['train','val','test']
    dss = ['organsmnist-32','dermamnist-32','fracturemnist3d-32','organmnist3d-32']
    for ds in dss:
        for part in parts:
            p = {'basedir': basedir, 'data_folder': mnist_datafolder, 'out_folder': '', 'enc': 'frqi', 'm': 20, 'n': 20, 'reo': 'linear', 'ds': ds, 'partition': part}
            out_folder = os.path.join(basedir,'results',f'{ds}_n{p["n"]}_m{p["m"]}')
            outfile = os.path.join(basedir,'scripts',f'aqce_{ds}_n{p["n"]}_m{p["m"]}_{part}.sh')
            batch_lines.append(f'sbatch {outfile}\n')
            p['out_folder'] = out_folder
            write_slurm_job_file(outfile, p)
    with open(os.path.join(basedir,'scripts','batch_32.sh'), 'w') as wf:
            wf.writelines(batch_lines)


def write_scripts_v4_32_m50():
    basedir = '/home/hps1/q0000053/projects/aqce_v4'
    #basedir = '/mnt/c/Users/Max/Documents/projects/qfa/density/tmp'
    mnist_datafolder = os.path.join(basedir,'data','medmnist')
    n_splits = 10
    batch_lines = []
    parts = ['train','val','test']
    dss = {'organmnist3d-32': [971,161,610]}
    for ds in dss:
        for ip, part in enumerate(parts):
            n = dss[ds][ip]
            chunk_size = int(np.ceil(n/n_splits))
            ic = 0
            for istart in range(0,n,chunk_size):
                p = {'basedir': basedir, 'data_folder': mnist_datafolder, 'out_folder': '',
                     'enc': 'frqi', 'm': 50, 'n': 20, 'reo': 'linear', 'ds': ds,
                     'partition': part, 'ind_start': istart, 'n_samples': min(chunk_size,n-istart)}
                out_folder = os.path.join(basedir,'results',f'{ds}_n{p["n"]}_m{p["m"]}')
                outfile = os.path.join(basedir,'scripts',f'aqce_{ds}_n{p["n"]}_m{p["m"]}_{part}_chunk{ic}.sh')
                batch_lines.append(f'sbatch {outfile}\n')
                p['out_folder'] = out_folder
                write_slurm_job_file(outfile, p)
                ic += 1
    with open(os.path.join(basedir,'scripts','batch_32_m50.sh'), 'w') as wf:
        wf.writelines(batch_lines)

def write_scripts_v4_32_patches():
    basedir = '/home/hps1/q0000053/projects/aqce_v4'
    #basedir = '/mnt/c/Users/Max/Documents/projects/qfa/density/tmp'
    mnist_datafolder = os.path.join(basedir,'data','medmnist')
    n_splits = 10
    batch_lines = []
    parts = ['train','val','test']
    dss = {'fracturemnist3d-32': [1027,103,240]}
    for ds in dss:
        for ip, part in enumerate(parts):
            n = dss[ds][ip]
            chunk_size = int(np.ceil(n/n_splits))
            ic = 0
            for istart in range(0,n,chunk_size):
                p = {'basedir': basedir, 'data_folder': mnist_datafolder, 'out_folder': '',
                     'enc': 'frqi', 'm': 20, 'n': 20, 'reo': 'linear', 'ds': ds, 'npat': 4,
                     'partition': part, 'ind_start': istart, 'n_samples': min(chunk_size,n-istart)}
                out_folder = os.path.join(basedir,'results',f'{ds}_n{p["n"]}_m{p["m"]}_4patches')
                outfile = os.path.join(basedir,'scripts',f'aqce_{ds}_n{p["n"]}_m{p["m"]}_4patches_{part}_chunk{ic}.sh')
                batch_lines.append(f'sbatch {outfile}\n')
                p['out_folder'] = out_folder
                write_slurm_job_file(outfile, p)
                ic += 1
    with open(os.path.join(basedir,'scripts','batch_32_4patches.sh'), 'w') as wf:
        wf.writelines(batch_lines)


def write_scripts_v4_64():
    basedir = '/home/hps1/q0000053/projects/aqce_v4'
    #basedir = '/mnt/c/Users/Max/Documents/projects/qfa/density/tmp'
    mnist_datafolder = os.path.join(basedir,'data','medmnist')
    n_splits = 10
    batch_lines = []
    parts = ['train','val','test']
    dss = {'organsmnist-64': [13932,2452,8827],'dermamnist-64': [7007,1003,2005],
           'fracturemnist3d-64': [1027,103,240],'organmnist3d-64': [971,161,610]}
    for ds in dss:
        for ip, part in enumerate(parts):
            n = dss[ds][ip]
            chunk_size = int(np.ceil(n/n_splits))
            ic = 0
            for istart in range(0,n,chunk_size):
                p = {'basedir': basedir, 'data_folder': mnist_datafolder, 'out_folder': '',
                     'enc': 'frqi', 'm': 20, 'n': 20, 'reo': 'linear', 'ds': ds,
                     'partition': part, 'ind_start': istart, 'n_samples': min(chunk_size,n-istart)}
                out_folder = os.path.join(basedir,'results',f'{ds}_n{p["n"]}_m{p["m"]}')
                outfile = os.path.join(basedir,'scripts',f'aqce_{ds}_n{p["n"]}_m{p["m"]}_{part}_chunk{ic}.sh')
                batch_lines.append(f'sbatch {outfile}\n')
                p['out_folder'] = out_folder
                write_slurm_job_file(outfile, p)
                ic += 1
    with open(os.path.join(basedir,'scripts','batch_64.sh'), 'w') as wf:
        wf.writelines(batch_lines)


if __name__ == '__main__':
    #test()
    #pre_download_mnist('/home/hps1/q0000053/projects/aqce_v3/data/medmnist')
    #write_scripts_v3_ds()
    #write_scripts_v3_sp()
    #write_scripts_v4_32()
    #write_scripts_v4_64()
    #export_labels_wrapper()
    write_scripts_v4_32_m50()
    write_scripts_v4_32_patches()