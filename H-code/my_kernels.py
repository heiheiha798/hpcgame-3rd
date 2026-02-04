import kdt
from typing import Dict


def calculate_num_jobs(task_args: Dict[str, int]) -> int:
    N = task_args['N']
    BLOCK_SIZE = 8192
    num_jobs = N // BLOCK_SIZE
    return num_jobs


@kdt.kernel(num_jobs_calculator=calculate_num_jobs)
def vector_add_kernel(task_args: Dict[str, int], io_tensors: Dict[str, kdt.Tile]):
    BLOCK_SIZE = 8192
    N = task_args['N']
    job_id = kdt.get_job_id()

    start_idx = job_id * BLOCK_SIZE
    end_idx = start_idx + BLOCK_SIZE

    a_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype='float32')
    b_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype='float32')
    c_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype='float32')

    kdt.load(io_tensors['a'][start_idx:end_idx], a_tile)
    kdt.load(io_tensors['b'][start_idx:end_idx], b_tile)

    kdt.add(a_tile, b_tile, c_tile)

    kdt.store(c_tile, io_tensors['c'][start_idx:end_idx])


def get_kernel(task_id: int) -> kdt.KernelFunction:
    if task_id == 1:
        return vector_add_kernel
    else:
        raise ValueError(f"Task {task_id} not implemented yet")
