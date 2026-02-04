import kdt
from typing import Dict


def calculate_num_jobs(task_args: Dict[str, int]) -> int:
    N = task_args['N']
    num_jobs = 1
    return num_jobs


@kdt.kernel(num_jobs_calculator=calculate_num_jobs)
def vector_add_kernel(task_args: Dict[str, int], io_tensors: Dict[str, kdt.Tile]):
    N = task_args['N']
    TILE_SIZE = 4096

    a0 = kdt.alloc_spm((TILE_SIZE,), dtype='float32')
    b0 = kdt.alloc_spm((TILE_SIZE,), dtype='float32')
    c0 = kdt.alloc_spm((TILE_SIZE,), dtype='float32')
    a1 = kdt.alloc_spm((TILE_SIZE,), dtype='float32')
    b1 = kdt.alloc_spm((TILE_SIZE,), dtype='float32')
    c1 = kdt.alloc_spm((TILE_SIZE,), dtype='float32')

    num_tiles = N // (2 * TILE_SIZE)

    for i in range(num_tiles):
        base = i * 2 * TILE_SIZE
        idx0 = base
        idx1 = base + TILE_SIZE
        idx2 = base + 2 * TILE_SIZE

        kdt.load(io_tensors['a'][idx0:idx1], a0)
        kdt.load(io_tensors['b'][idx0:idx1], b0)
        kdt.load(io_tensors['a'][idx1:idx2], a1)
        kdt.load(io_tensors['b'][idx1:idx2], b1)

        kdt.add(a0, b0, c0)
        kdt.add(a1, b1, c1)

        kdt.store(c0, io_tensors['c'][idx0:idx1])
        kdt.store(c1, io_tensors['c'][idx1:idx2])


def get_kernel(task_id: int) -> kdt.KernelFunction:
    if task_id == 1:
        return vector_add_kernel
    else:
        raise ValueError(f"Task {task_id} not implemented yet")
