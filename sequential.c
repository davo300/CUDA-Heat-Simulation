/*
Matt Davies - COMP-4400 Assignment 2

sequential.c

Description:
    CPU-based Jacobi heat diffusion simulation for a classroom.
    The room has walls at 20°C, a top-centered heater at 100°C,
    and initial interior temperature -20°C. The simulation runs
    until temperature changes between iterations are below epsilon.

Compile:
    gcc -O2 -std=c99 sequential.c -o sequential -lm 

Run:
    ./sequential <rows> <cols> [epsilon]
    Example:
        ./sequential 640 360 0.01
*/

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

static const double WALL_TEMP       = 20.0;
static const double HEATER_TEMP     = 100.0;
static const double INITIAL_TEMP    = -20.0;
static const double HEATER_RATIO    = 0.30;
static const int    HEATER_HEIGHT   = 4;
static const double EPSILON_DEFAULT = 1e-2;

// Compute 1D array index from 2D coordinates
#define INDEX(row,col,numCols) ((size_t)(row)*(size_t)(numCols) + (size_t)(col))

/*
Initialize the temperature grid and fixed cells mask.
Walls are fixed at WALL_TEMP, heater cells are fixed at HEATER_TEMP,
and interior cells are initialized to INITIAL_TEMP.
Fixed cells are marked with 255 in the mask array.
*/
static void initializeRoom(double *grid, uint8_t *fixedMask, int numRows, int numCols)
{
    size_t totalCells = (size_t)numRows * (size_t)numCols;

    for (size_t idx = 0; idx < totalCells; ++idx)
    {
        grid[idx] = INITIAL_TEMP;
        fixedMask[idx] = 0;
    }

    // Set wall temperatures and mark as fixed
    for (int c = 0; c < numCols; ++c)
    {
        grid[INDEX(0, c, numCols)] = WALL_TEMP;          fixedMask[INDEX(0, c, numCols)] = 255;
        grid[INDEX(numRows-1, c, numCols)] = WALL_TEMP; fixedMask[INDEX(numRows-1, c, numCols)] = 255;
    }
    for (int r = 0; r < numRows; ++r)
    {
        grid[INDEX(r, 0, numCols)] = WALL_TEMP;          fixedMask[INDEX(r, 0, numCols)] = 255;
        grid[INDEX(r, numCols-1, numCols)] = WALL_TEMP; fixedMask[INDEX(r, numCols-1, numCols)] = 255;
    }

    // Set heater region (top-centered)
    int heaterWidth = (int)lround(numCols * HEATER_RATIO);
    if (heaterWidth < 1) heaterWidth = 1;
    int leftEdge = (numCols - heaterWidth) / 2;
    int height = (HEATER_HEIGHT < numRows) ? HEATER_HEIGHT : numRows;

    for (int r = 0; r < height; ++r)
        for (int c = leftEdge; c < leftEdge + heaterWidth; ++c)
        {
            grid[INDEX(r, c, numCols)] = HEATER_TEMP;
            fixedMask[INDEX(r, c, numCols)] = 255;
        }
}

int main(int argc, char **argv)
{
    int rows, cols;
    double epsilon;

    // Parse command-line arguments for room dimensions and optional epsilon
    if (argc < 3 || argc > 4)
    {
        fprintf(stderr, "Usage: %s <rows> <cols> [epsilon]\n", argv[0]);
        return 1;
    }

    rows = atoi(argv[1]);
    cols = atoi(argv[2]);

    // Assign epsilon: user-provided or default
    if (argc == 4) {
        epsilon = atof(argv[3]);
    }
    else {
        epsilon = EPSILON_DEFAULT;
    }

    if (rows <= 1 || cols <= 1) {
        return 1; // invalid grid size
    }

    size_t totalCells = (size_t)rows * (size_t)cols;

    // Allocate grids for Jacobi iteration and mask for fixed cells
    double *currentGrid = (double *)malloc(totalCells * sizeof(double));
    double *nextGrid    = (double *)malloc(totalCells * sizeof(double));
    uint8_t *fixedCells = (uint8_t *)malloc(totalCells * sizeof(uint8_t));

    if (!currentGrid || !nextGrid || !fixedCells)
    {
        free(currentGrid);
        free(nextGrid);
        free(fixedCells);
        return 1;
    }

    // Initialize walls, heater, and interior cells
    initializeRoom(currentGrid, fixedCells, rows, cols);

    // Copy initial state to nextGrid for first iteration
    for (size_t i = 0; i < totalCells; ++i) {
        nextGrid[i] = currentGrid[i];
    }
        
    clock_t startTime = clock();
    int iterationCount = 0;

    while (1)
    {
        double maxChange = 0.0; // track the largest temperature change

        // Compute new temperatures for interior cells
        for (int r = 1; r < rows-1; ++r)
        {
            for (int c = 1; c < cols-1; ++c)
            {
                size_t idx = INDEX(r, c, cols);

                // Skip fixed cells (walls and heater)
                if (fixedCells[idx]) 
                {
                    nextGrid[idx] = currentGrid[idx];
                    continue;
                }

                // Jacobi update: average of four neighbors
                double up    = currentGrid[INDEX(r-1, c, cols)];
                double down  = currentGrid[INDEX(r+1, c, cols)];
                double left  = currentGrid[INDEX(r, c-1, cols)];
                double right = currentGrid[INDEX(r, c+1, cols)];

                double newTemp = 0.25 * (up + down + left + right);
                nextGrid[idx] = newTemp;

                // Track maximum change to check convergence
                double delta = fabs(newTemp - currentGrid[idx]);
                if (delta > maxChange) maxChange = delta;
            }
        }

        // Swap grids instead of copying back to save time/memory
        double *tmp = currentGrid;
        currentGrid = nextGrid;
        nextGrid = tmp;
        iterationCount++;

        // Convergence check: exit loop if all changes below epsilon
        if (maxChange < epsilon) break;
    }

    clock_t endTime = clock();
    double elapsedMs = 1000.0 * (double)(endTime - startTime) / (double)CLOCKS_PER_SEC;

    printf("Iterations: %d\n", iterationCount);
    printf("Computation time: %.3f ms\n", elapsedMs);

    // Write final grid to file (tab-separated)
    FILE *outFile = fopen("mat-sequential.dat", "w");
    if (!outFile)
    {
        free(currentGrid); free(nextGrid); free(fixedCells);
        return 1;
    }

    for (int r = 0; r < rows; ++r)
    {
        for (int c = 0; c < cols; ++c)
        {
            fprintf(outFile, "%.6f", currentGrid[INDEX(r, c, cols)]);
            if (c < cols-1) fputc('\t', outFile);
        }
        fputc('\n', outFile);
    }
    // free resources
    fclose(outFile);
    free(currentGrid); free(nextGrid); free(fixedCells);

    return 0;
}
