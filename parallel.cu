/*
Matt Davies - COMP-4400 Assignment 2

parallel.cu

Description:
    GPU-based Jacobi heat diffusion simulation for a classroom.
    The simulation uses CUDA to compute fixed number of iterations.
    Walls are at 20°C, top-centered heater at 100°C, and interior
    at -20°C. Results are written to mat-parallel.dat.
    
Compile:
    nvcc -O2 -o parallel parallel.cu

Run:
    ./parallel <rows> <cols> <iters> <blockX> <blockY> <gridX> <gridY>
    Example:
        ./parallel 640 360 2662 32 8 0 0
*/

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

// Fixed constants for classroom simulation
static const double WALL_TEMP       = 20.0;    // Wall temperature
static const double HEATER_TEMP     = 100.0;   // Heater temperature
static const double INIT_TEMP       = -20.0;   // Initial interior temperature
static const double HEATER_FRAC     = 0.30;    // Fraction of top wall covered by heater
static const int    HEATER_THICK    = 4;       // Number of rows for the heater

// Macro to compute linear index in 2D array
#define IDX(i,j,cols) ((size_t)(i)*(size_t)(cols) + (size_t)(j))

// Initialize grid and fixed-cell mask on the host
static void initializeFixedCells(double *hostGrid, uint8_t *hostMask, int nRows, int nCols)
{
    size_t totalCells = (size_t)nRows * (size_t)nCols;

    // Set all interior cells to INIT_TEMP and mask to 0
    for (size_t idx = 0; idx < totalCells; ++idx)
    {
        hostGrid[idx] = INIT_TEMP;
        hostMask[idx] = 0;
    }

    // Set boundary walls (top, bottom, left, right) to WALL_TEMP
    for (int j = 0; j < nCols; ++j)
    {
        hostGrid[IDX(0, j, nCols)]           = WALL_TEMP; hostMask[IDX(0, j, nCols)]           = 255;
        hostGrid[IDX(nRows - 1, j, nCols)]  = WALL_TEMP; hostMask[IDX(nRows - 1, j, nCols)]  = 255;
    }
    for (int i = 0; i < nRows; ++i)
    {
        hostGrid[IDX(i, 0, nCols)]           = WALL_TEMP; hostMask[IDX(i, 0, nCols)]           = 255;
        hostGrid[IDX(i, nCols - 1, nCols)]  = WALL_TEMP; hostMask[IDX(i, nCols - 1, nCols)]  = 255;
    }

    // Compute heater width and position (centered top)
    int heaterWidth = (int)lround(nCols * HEATER_FRAC);
    if (heaterWidth < 1) heaterWidth = 1;
    int heaterLeft  = (nCols - heaterWidth) / 2;
    int heaterRows  = (HEATER_THICK < nRows) ? HEATER_THICK : nRows;

    // Set heater cells
    for (int i = 0; i < heaterRows; ++i)
        for (int j = heaterLeft; j < heaterLeft + heaterWidth; ++j)
        {
            hostGrid[IDX(i, j, nCols)] = HEATER_TEMP;
            hostMask[IDX(i, j, nCols)] = 255; // mark as fixed
        }
}

// GPU kernel: one Jacobi iteration
__global__ void jacobiIterationKernel(int nRows, int nCols,
                                      const double *inputGrid,
                                      double *outputGrid,
                                      const uint8_t *fixedMask)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    // Skip threads outside the grid
    if (row >= nRows || col >= nCols) return;

    size_t idx = IDX(row, col, nCols);

    // Copy through if cell is fixed or a boundary
    if (fixedMask[idx] || row == 0 || row == nRows - 1 || col == 0 || col == nCols - 1)
    {
        outputGrid[idx] = inputGrid[idx];
        return;
    }

    // Compute average of neighbors
    double up    = inputGrid[IDX(row - 1, col, nCols)];
    double down  = inputGrid[IDX(row + 1, col, nCols)];
    double left  = inputGrid[IDX(row, col - 1, nCols)];
    double right = inputGrid[IDX(row, col + 1, nCols)];

    outputGrid[idx] = 0.25 * (up + down + left + right);
}

int main(int argc, char **argv)
{
    if (argc != 8)
    {
        fprintf(stderr, "Usage: %s <rows> <cols> <iterations> <blockX> <blockY> <gridX> <gridY>\n", argv[0]);
        return 1;
    }

    // input arguments
    int nRows = atoi(argv[1]);
    int nCols = atoi(argv[2]);
    int nIters = atoi(argv[3]);
    int blockX = atoi(argv[4]);
    int blockY = atoi(argv[5]);
    int gridX = atoi(argv[6]);
    int gridY = atoi(argv[7]);

    if (nRows <= 1 || nCols <= 1 || nIters <= 0 || blockX <= 0 || blockY <= 0) return 1;

    // Auto-compute grid dimensions if 0
    if (gridX == 0) gridX = (nCols + blockX - 1) / blockX;
    if (gridY == 0) gridY = (nRows + blockY - 1) / blockY;

    dim3 block(blockX, blockY, 1);
    dim3 grid(gridX, gridY, 1);

    // Allocate host memory
    size_t totalCells = (size_t)nRows * (size_t)nCols;
    double *hostGrid = (double *)malloc(totalCells * sizeof(double));
    uint8_t *hostMask = (uint8_t *)malloc(totalCells * sizeof(uint8_t));
    if (!hostGrid || !hostMask) { free(hostGrid); free(hostMask); return 1; }

    initializeFixedCells(hostGrid, hostMask, nRows, nCols);

    // Allocate device memory
    double *devGridA = NULL, *devGridB = NULL;
    uint8_t *devMask = NULL;
    cudaMalloc((void **)&devGridA, totalCells * sizeof(double));
    cudaMalloc((void **)&devGridB, totalCells * sizeof(double));
    cudaMalloc((void **)&devMask, totalCells * sizeof(uint8_t));

    // Copy initial data to device
    cudaMemcpy(devGridA, hostGrid, totalCells * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(devGridB, hostGrid, totalCells * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(devMask, hostMask, totalCells * sizeof(uint8_t), cudaMemcpyHostToDevice);

    // CUDA events for timing
    cudaEvent_t startEvent, stopEvent;
    cudaEventCreate(&startEvent);
    cudaEventCreate(&stopEvent);
    cudaEventRecord(startEvent);

    // Main Jacobi iteration loop
    for (int iter = 0; iter < nIters; ++iter)
    {
        jacobiIterationKernel<<<grid, block>>>(nRows, nCols, devGridA, devGridB, devMask);

        // Swap buffers (ping-pong)
        double *tmp = devGridA; devGridA = devGridB; devGridB = tmp;
    }

    cudaEventRecord(stopEvent);
    cudaEventSynchronize(stopEvent);

    float elapsedMs = 0.0f;
    cudaEventElapsedTime(&elapsedMs, startEvent, stopEvent);
    printf("GPU computation time: %.3f ms\n", elapsedMs);

    // Copy result back to host
    cudaMemcpy(hostGrid, devGridA, totalCells * sizeof(double), cudaMemcpyDeviceToHost);

    // Write grid to file
    FILE *outFile = fopen("mat-parallel.dat", "w");
    if (!outFile)
    {
        cudaFree(devGridA); cudaFree(devGridB); cudaFree(devMask);
        free(hostGrid); free(hostMask);
        return 1;
    }

    for (int i = 0; i < nRows; ++i)
    {
        for (int j = 0; j < nCols; ++j)
        {
            fprintf(outFile, "%.6f", hostGrid[IDX(i,j,nCols)]);
            if (j < nCols - 1) fputc('\t', outFile); // tab between columns
        }
        fputc('\n', outFile); // newline per row
    }
    fclose(outFile);

    // Free resources
    cudaEventDestroy(startEvent);
    cudaEventDestroy(stopEvent);
    cudaFree(devGridA);
    cudaFree(devGridB);
    cudaFree(devMask);
    free(hostGrid);
    free(hostMask);

    return 0;
}
