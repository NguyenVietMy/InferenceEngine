# Log

## Environment (S11, 2026-12-06)

| | |
|---|---|
| GPU | RTX 4090 Laptop, compute capability 8.9 |
| Driver | 621.40 |
| CUDA (nvcc) | 13.3.73 |
| CMake | 4.5.1 |
| g++ | 11.4.0 |
| OS | Ubuntu 22.04 on WSL2 |

## Build and test

```
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build && ctest --test-dir build
```
