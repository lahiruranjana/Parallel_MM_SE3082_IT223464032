=========================================
README: PARALLEL MATRIX MULTIPLICATION
=========================================

ASSIGNMENT ID: IT23464032
STUDENT NAME: M A L R Karunasekara

REQUIRED ENVIRONMENT:
This code was developed and tested on **Windows Subsystem for Linux (WSL)** running an Ubuntu distribution.
The compiler toolchain relies on standard Linux packages for GCC, OpenMPI, and the NVIDIA CUDA Toolkit.

REQUIRED PACKAGES (If not already installed in WSL):
The following packages may need to be installed using the 'sudo apt install' command:
- **OpenMPI:** openmpi-bin, libopenmpi-dev (provides mpicc and mpiexec)
- **CUDA:** nvidia-cuda-toolkit (provides nvcc)

=========================================
I. COMPILATION INSTRUCTIONS
=========================================

Execute the following commands from the root of the 'Source Code' directory in a WSL Terminal:

1. Serial:
   gcc -o Serial/serial.exe Serial/mm_serial.c -lm

2. OpenMP:
   gcc -o OpenMP/omp.exe OpenMP/mm_omp.c -fopenmp -lm

3. MPI:
   mpicc -o MPI/mpi.exe MPI/mm_mpi.c -lm

4. CUDA:
   nvcc -o CUDA/cuda.exe CUDA/mm_cuda.cu

=========================================
II. EXECUTION INSTRUCTIONS
=========================================

All programs run a Square Matrix Multiplication with N=2048 (as defined in the source files).
Execute the following commands from the root of the 'Source Code' directory:

1. Serial (Baseline):
   ./Serial/serial.exe

2. OpenMP (Execution for P=8 Threads):
   ./OpenMP/omp.exe 8

3. MPI (Execution for P=8 Processes):
   mpiexec -n 8 ./MPI/mpi.exe
   
   NOTE: If this fails with "not enough slots available," use the oversubscribe flag:
   mpiexec --oversubscribe -n 8 ./MPI/mpi.exe

4. CUDA (GPU Execution):
   ./CUDA/cuda.exe

=========================================
III. OUTPUT VERIFICATION
=========================================
The output for each program includes the calculated time (in seconds) and a verification message to confirm the matrix result is correct.
