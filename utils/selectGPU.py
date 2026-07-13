import os
import subprocess

def set_best_cuda_gpu(override_gpu: int | None = None, verbose: bool = False) -> int:
    if override_gpu is not None:
        selected = override_gpu
    else:
        out = subprocess.check_output([
            "nvidia-smi",
            "--query-gpu=index,memory.free,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]).decode().strip().splitlines()
        gpus = []
        for line in out:
            idx, free, temp = map(int, line.split(","))
            gpus.append((idx, free, temp))
        gpus_sorted = sorted(
            gpus,
            key=lambda x: (
                -x[1],
                x[2],
                x[0] == 0,
                x[0],
            ),
        )
        if verbose:
            print(f'GPU\tFree Mem\tTemp')
            for gpu in gpus_sorted:
                print(f'{gpu[0]}\t{gpu[1]:8d}\t{gpu[2]}')
        selected = gpus_sorted[0][0]
        if verbose:
            print(f'Selected {selected}')
        
    os.environ["CUDA_VISIBLE_DEVICES"] = str(selected)
    if verbose:
        print(f"Using physical GPU {selected}")
    return selected

def auto_set(override = None, verbose = False):
    gpu = set_best_cuda_gpu(override, verbose)
    if verbose:
        print(f'Best GPU:{gpu}\tSetting...',end = '')
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    if verbose:
        print(f'[Check]')

if __name__ == '__main__':
    # gpu = set_best_cuda_gpu(7)
    gpu = set_best_cuda_gpu()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
