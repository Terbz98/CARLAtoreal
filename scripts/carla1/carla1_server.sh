#!/bin/bash
# Start CARLA 1.0 (UE 5.8) on Ubuntu 20.04 without sudo: run the server through Ubuntu 22.04's glibc 2.35 loader,
# unpacked in ~/carla1_glibc/root. System libraries (NVIDIA/Vulkan drivers) still come from /usr/lib.
R=$HOME/carla1_glibc/root/lib/x86_64-linux-gnu
C=${CARLA1_ROOT:-$HOME/carla/simulator/CARLA_1.0/Carla-1.0-Linux-Shipping}
BIN=$C/CarlaUnreal/Binaries/Linux/CarlaUnreal-Linux-Shipping
LP="$R:$C/CarlaUnreal/Binaries/Linux:$C/Engine/Binaries/Linux:/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu"
exec $C/CarlaUnreal/Binaries/Linux/ld-glibc235.so --library-path "$LP" "$BIN" CarlaUnreal "$@"
