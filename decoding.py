import numpy as np
import qiskit.qasm2
import qiskit.qasm3
from qiskit.quantum_info import Statevector


def _decode_trig(amplitudes):
    return np.arccos(np.clip(amplitudes.real, -1, 1)) * 2 / np.pi


def decode_frqi(state):
    return _decode_trig(state.reshape(-1, 2)[:, 0])


def decode_rgb(state):
    amplitudes = state.ravel()
    channel_size = amplitudes.size // 8
    return _decode_trig(amplitudes[:3 * channel_size])


def decode_grayscale(state):
    pixels = np.abs(state)
    peak = pixels.max()
    return pixels / peak if peak else pixels


def hierarchical_index(n, ndim=2):
    tile = np.arange(2**ndim).reshape((2,) * ndim)
    index = np.zeros((1,) * ndim, dtype=int)
    for _ in range(n):
        index = np.kron(index * tile.size, np.ones_like(tile)) + np.tile(tile, index.shape)
    return index


def linear_index(n, ndim=2):
    """Return row-major indices for an ndim-dimensional grid with sides of length 2**n."""
    side = 2**n
    return np.arange(side**ndim).reshape((side,) * ndim)


def _normalize_decoding_state(state, size):
    amplitudes = state.reshape(size)
    if amplitudes.sum() < 0:
        amplitudes = -amplitudes
    return (amplitudes - amplitudes.min()) / np.ptp(amplitudes)


def _image_order(shape, indexing):
    side = shape[0]
    if any(length != side for length in shape) or side < 1 or side & (side - 1):
        raise ValueError(f'{indexing.capitalize()} indexing requires equal power-of-two spatial dimensions')
    levels = int(np.log2(side))
    index = linear_index if indexing == 'linear' else hierarchical_index
    return index(levels, ndim=len(shape)).ravel()


def FRQI_decoding_aqce(state, shape=(32, 32), indexing='hierarchical'):
    pixel_count = np.prod(shape)
    pixels = decode_frqi(_normalize_decoding_state(state, 2 * pixel_count))
    if indexing in ('hierarchical', 'linear'):
        pixels = pixels[_image_order(shape, indexing)]
    return pixels.reshape(shape).squeeze()

def grayscale_decoding_aqce(state, shape=(32, 32), indexing='hierarchical'):
    pixel_count = np.prod(shape)
    pixels = decode_grayscale(state.reshape(pixel_count))
    if indexing in ('hierarchical', 'linear'):
        pixels = pixels[_image_order(shape, indexing)]
    return pixels.reshape(shape).squeeze()


def color_decoding_aqce(state, shape=(32, 32), indexing='hierarchical'):
    pixel_count = np.prod(shape)
    # The fourth channel block is padding. Normalize the RGB amplitudes together.
    channels = decode_grayscale(state.ravel()[:3 * pixel_count]).reshape(3, pixel_count)
    if indexing in ('hierarchical', 'linear'):
        channels = channels[:, _image_order(shape, indexing)]
    return channels.reshape(3, *shape)


def MCRQI_decoding_aqce(state, shape=(32, 32), indexing='hierarchical'):
    pixel_count = np.prod(shape)
    channels = decode_rgb(_normalize_decoding_state(state, 8 * pixel_count)).reshape(3, pixel_count)
    if indexing in ('hierarchical', 'linear'):
        channels = channels[:, _image_order(shape, indexing)].reshape(3, *shape)
    return channels.squeeze()


def move_qubits_left(states, num=1):
    batch_size = states.shape[0] if states.ndim > 1 else 1
    states = states.reshape(batch_size, -1)
    num_qubits = int(np.log2(states.shape[1]))
    states = states.reshape(batch_size, *(2,) * num_qubits)
    axes = (0, *range(num + 1, num_qubits + 1), *range(1, num + 1))
    return states.transpose(axes).reshape(batch_size, -1)


def rebuild_image_from_qasm(
    qasm_file, qasm_version=3, imgres=32, encoding='amplitude', dim='2d', indexing='hierarchical',
):
    """Decode an AQCE circuit, inferring grayscale or RGB from the state size."""
    if encoding not in ('amplitude', 'frqi'):
        raise ValueError("encoding must be 'amplitude' or 'frqi'")
    if qasm_version == 2:
        circuit = qiskit.qasm2.load(
            qasm_file, custom_instructions=qiskit.qasm2.LEGACY_CUSTOM_INSTRUCTIONS
        )
    elif qasm_version == 3:
        circuit = qiskit.qasm3.load(qasm_file)
    else:
        raise ValueError('qasm_version must be 2 or 3')
    circuit.remove_final_measurements()
    state = Statevector.from_instruction(circuit).data

    shape = (imgres,) * (3 if dim == '3d' else 2)
    pixel_count = np.prod(shape)
    if encoding == 'amplitude' and state.size == pixel_count:
        image = grayscale_decoding_aqce(state, shape=shape, indexing=indexing)
    elif encoding == 'amplitude' and state.size == 4 * pixel_count:
        image = color_decoding_aqce(state, shape=shape, indexing=indexing)
    elif encoding == 'frqi' and state.size == 2 * pixel_count:
        state = move_qubits_left(state)
        image = FRQI_decoding_aqce(state, shape=shape, indexing=indexing)
    elif encoding == 'frqi' and state.size == 8 * pixel_count:
        image = MCRQI_decoding_aqce(state, shape=shape, indexing=indexing)
    else:
        raise ValueError(f'Cannot decode a state of size {state.size} as {encoding} for image shape {shape}')
    return image * 255., state
    #return image, state
