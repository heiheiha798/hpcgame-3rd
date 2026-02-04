import kdt
from typing import Dict


def calculate_num_jobs(task_args: Dict[str, int]) -> int:
    N = task_args['N']
    num_jobs = 1
    return num_jobs


@kdt.kernel(num_jobs_calculator=calculate_num_jobs)
def vector_add_kernel(task_args: Dict[str, int], io_tensors: Dict[str, kdt.Tile]):
    N = task_args['N']
    TILE_SIZE = 8192

    a_tile = kdt.alloc_spm((TILE_SIZE,), dtype='float32')
    b_tile = kdt.alloc_spm((TILE_SIZE,), dtype='float32')
    c_tile = kdt.alloc_spm((TILE_SIZE,), dtype='float32')

    for i in range(0, N, TILE_SIZE):
        start = i
        end = i + TILE_SIZE
        kdt.load(io_tensors['a'][start:end], a_tile)
        kdt.load(io_tensors['b'][start:end], b_tile)
        kdt.add(a_tile, b_tile, c_tile)
        kdt.store(c_tile, io_tensors['c'][start:end])


def get_kernel(task_id: int) -> kdt.KernelFunction:
    if task_id == 1:
        return vector_add_kernel
    else:
        raise ValueError(f"Task {task_id} not implemented yet")
