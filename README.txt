Matthew Davies
SID: 110121897
COMP-4400 Assignment 2
Parallell Programming - B
README.txt

1. First, open a new Google Colab project, name it A2-COMP-4400
2. Go to Runtime -> Change Runtime type -> select T4 GPU
3. Upload the sequential.c and parallel.cu files on the left sidebar.
4. In the first cell, paste the following compile code bash script.

How to compile in Google Colab:

    %%bash
    set -e  # stop on any error

    # Compile sequential version
    gcc -O3 -std=c11 -D_POSIX_C_SOURCE=199309L -o sequential sequential.c -lm -lrt

    # Compile CUDA version
    nvcc -O3 --fmad=false -arch=sm_75 -o parallel parallel.cu

5. Under the first cell, paste the following run code script to run both the programs and compare their stats.
you will notice the output shows Identical outputs.
Run code colab script:

    %%bash
    set -e  # stop on any error

    ROWS=640
    COLS=360
    EPS=0.01        # convergence epsilon (used only by sequential)
    BX=32
    BY=8
    GX=0            # auto-compute grid size X (in parallel)
    GY=0            # auto-compute grid size Y (in parallel)

    # --- Run Sequential Version ---
    echo "=== Running Sequential Version ==="
    SEQ_OUTPUT=$(./sequential $ROWS $COLS $EPS)
    echo "$SEQ_OUTPUT"

    ITER=$(awk '/Iterations:/{print $2}' <<< "$SEQ_OUTPUT")
    echo "ITER='$ITER'"

    echo "=== Running Parallel Version ==="
    ./parallel $ROWS $COLS $ITER $BX $BY $GX $GY


    # Show first few lines of each output for sanity check
    echo
    echo "--- First lines of mat-sequential.dat ---"
    head -n 5 mat-sequential.dat
    echo
    echo "--- First lines of mat-parallel.dat ---"
    head -n 5 mat-parallel.dat

    # Compare the results
    echo
    echo "=== Comparing Outputs ==="
    if diff -q mat-sequential.dat mat-parallel.dat >/dev/null; then
    echo "Identical outputs"
    else
    echo "Outputs differ!"
    fi

6. Next, we can make a table comparing multiple classroom sizes for Size, Iters, CPU(ms), GPU(ms), and Speedup(ms) for each 
Block(XxY) size.
Lets use the bash script to do this:
%%bash
set -e

# Classroom sizes to test
declare -a sizes=("256x256" "384x512" "512x512" "640x480" "1024x768")
# CUDA block configurations
declare -a blocks=("16 16" "32 8" "8 32")

EPS=0.01   # epsilon for sequential

# Print table header
printf "%-10s %-8s %-12s %-12s %-10s %-10s\n" "Classroom" "Iters" "CPU(ms)" "GPU(ms)" "Speedup" "Block(XxY)"
printf "%-10s %-8s %-12s %-12s %-10s %-10s\n" "---------" "------" "--------" "--------" "--------" "----------"

for size in "${sizes[@]}"; do
    ROWS=$(echo $size | cut -d'x' -f1)
    COLS=$(echo $size | cut -d'x' -f2)

    # Run sequential version
    SEQ_OUTPUT=$(./sequential $ROWS $COLS $EPS)
    ITERS=$(awk '/Iterations:/{print $2}' <<< "$SEQ_OUTPUT")
    CPU_TIME=$(awk '/Computation time:/{print $3}' <<< "$SEQ_OUTPUT")

    for b in "${blocks[@]}"; do
        BX=$(echo $b | cut -d' ' -f1)
        BY=$(echo $b | cut -d' ' -f2)
        GX=0
        GY=0

        # Run parallel version and capture GPU time (4th word)
        PAR_OUTPUT=$(./parallel $ROWS $COLS $ITERS $BX $BY $GX $GY 2>&1)
        GPU_TIME=$(echo "$PAR_OUTPUT" | awk '/GPU computation time:/{print $4}')

        # Only compute speedup if GPU time was found and valid
        if [[ -n "$GPU_TIME" && "$GPU_TIME" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
            SPEEDUP=$(awk -v cpu="$CPU_TIME" -v gpu="$GPU_TIME" 'BEGIN{printf "%.2f", cpu/gpu}')
        else
            GPU_TIME="N/A"
            SPEEDUP="N/A"
        fi

        # Print formatted table row
        printf "%-10s %-8s %-12s %-12s %-10s %-10s\n" "$size" "$ITERS" "$CPU_TIME" "$GPU_TIME" "$SPEEDUP" "${BX}x${BY}"
    done
done

You should see an output like this for example:
Classroom  Iters    CPU(ms)      GPU(ms)      Speedup    Block(XxY)
---------  ------   --------     --------     --------   ----------
256x256    2485     508.156      29.729       17.09      16x16     
256x256    2485     508.156      29.630       17.15      32x8      
256x256    2485     508.156      29.334       17.32      8x32      
384x512    2833     1238.389     70.801       17.49      16x16     
384x512    2833     1238.389     70.442       17.58      32x8      
384x512    2833     1238.389     71.029       17.43      8x32      
512x512    2833     1379.031     91.914       15.00      16x16     
512x512    2833     1379.031     89.825       15.35      32x8      
512x512    2833     1379.031     85.210       16.18      8x32      
640x480    2808     1684.703     109.896      15.33      16x16     
640x480    2808     1684.703     109.817      15.34      32x8      
640x480    2808     1684.703     91.792       18.35      8x32      
1024x768   2900     5377.731     258.964      20.77      16x16     
1024x768   2900     5377.731     175.879      30.58      32x8      
1024x768   2900     5377.731     179.450      29.97      8x32  
