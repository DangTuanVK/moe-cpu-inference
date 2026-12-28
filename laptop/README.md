# Measurement on a laptop

`measure.sh` compares the baseline and the modified engine on a laptop with Linux or WSL2, using the prompts of the paper.

**Requirements.** An Intel CPU with AVX-VNNI and GFNI (for example Core Ultra) or a CPU with AVX-512 VNNI; GCC 11 or later (13 recommended for Core Ultra); Python 3; about 27 GB of memory available to Linux; about 50 GB of free disk space. The weights need 24 GB of memory and the engine about 1 GB more. The Engram file is read from disk when needed.

**WSL2.** By default WSL2 uses only part of the memory. Create `C:\Users\<name>\.wslconfig` with

```
[wsl2]
memory=28GB
swap=8GB
```

and run `wsl --shutdown` in PowerShell. Keep the repository and the model in the Linux file system, not under `/mnt/c`.

**Steps**

```
sudo apt install -y build-essential git python3
./build.sh                       # in the root folder of the repository
cd laptop
QUICK=1 ./measure.sh             # short check
./measure.sh                     # full measurement
```

Before the full measurement, connect the charger, select the best-performance power mode, close other programs and turn off sleep. The script first measures the memory bandwidth and looks for the fastest thread count of each program. It then runs every configuration three times in a rotated order with pauses for cooling. If it is stopped, run it again to continue.

The result is in `results/summary.txt`: median speeds, the spread between runs, the speedup over the baseline, and whether all programs generated the same text. Warnings are printed when other programs in Linux used the CPU, when the weights were read from disk again, or when the spread is above 5%. Programs running in Windows are not visible to the script.

On CPUs without AVX-512 the 256-bit kernels of the original engine are used in all parts, so the AVX-512 kernels of Section 5.5 are not tested.
