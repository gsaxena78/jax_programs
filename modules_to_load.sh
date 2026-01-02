# Load the following to install / program JAX

module purge
module load intel/2025.1 mkl/2025.1 impi/2021.15
module load hdf5/1.14.1-2
module load python/3.12.1-gcc
module load cuda/12.2
module load nccl/2.20.5
# module load cudnn/9.6.0-cuda12 --> installed different version of cudnn inside virtual env. so no need
unset PYTHONPATH