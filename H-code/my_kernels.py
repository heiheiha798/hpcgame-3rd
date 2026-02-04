import kdt
from typing import Dict


def calculate_num_jobs_task1(task_args: Dict[str, int]) -> int:
    return 1


@kdt.kernel(num_jobs_calculator=calculate_num_jobs_task1)
def vector_add_kernel(task_args: Dict[str, int], io_tensors: Dict[str, kdt.Tile]):
    N = task_args['N']
    TILE_SIZE = 4096  # 每个tile处理4096个元素
    
    # Double buffering for pipelining: hide memory latency
    a0 = kdt.alloc_spm((TILE_SIZE,), dtype='float32')
    b0 = kdt.alloc_spm((TILE_SIZE,), dtype='float32')
    c0 = kdt.alloc_spm((TILE_SIZE,), dtype='float32')
    a1 = kdt.alloc_spm((TILE_SIZE,), dtype='float32')
    b1 = kdt.alloc_spm((TILE_SIZE,), dtype='float32')
    c1 = kdt.alloc_spm((TILE_SIZE,), dtype='float32')

    num_tiles = N // TILE_SIZE

    # Prologue: load first tile
    kdt.load(io_tensors['a'][0:TILE_SIZE], a0)
    kdt.load(io_tensors['b'][0:TILE_SIZE], b0)

    for i in range(num_tiles - 1):
        idx_curr = i * TILE_SIZE
        idx_next = (i + 1) * TILE_SIZE
        idx_next_end = idx_next + TILE_SIZE

        if i % 2 == 0:
            # Load next tile into buffer 1
            kdt.load(io_tensors['a'][idx_next:idx_next_end], a1)
            kdt.load(io_tensors['b'][idx_next:idx_next_end], b1)
            # Compute on buffer 0
            kdt.add(a0, b0, c0)
            # Store buffer 0
            kdt.store(c0, io_tensors['c'][idx_curr:idx_curr + TILE_SIZE])
        else:
            # Load next tile into buffer 0
            kdt.load(io_tensors['a'][idx_next:idx_next_end], a0)
            kdt.load(io_tensors['b'][idx_next:idx_next_end], b0)
            # Compute on buffer 1
            kdt.add(a1, b1, c1)
            # Store buffer 1
            kdt.store(c1, io_tensors['c'][idx_curr:idx_curr + TILE_SIZE])

    # Epilogue: process last tile
    last_idx = (num_tiles - 1) * TILE_SIZE
    if (num_tiles - 1) % 2 == 0:
        kdt.add(a0, b0, c0)
        kdt.store(c0, io_tensors['c'][last_idx:last_idx + TILE_SIZE])
    else:
        kdt.add(a1, b1, c1)
        kdt.store(c1, io_tensors['c'][last_idx:last_idx + TILE_SIZE])


def get_kernel(task_id: int) -> kdt.KernelFunction:
    if task_id == 1:
        return vector_add_kernel
    else:
        raise ValueError(f"Task {task_id} not implemented yet")
