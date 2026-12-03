# CARLA 1.0 (Unreal Engine 5.8) on Ubuntu 20.04, no sudo

CARLA 1.0 officially needs Ubuntu 22.04+ (glibc 2.35); its server and Python wheel fail on 20.04 (glibc 2.31).
Both run unchanged if they are started through Ubuntu 22.04's dynamic loader, unpacked in your home directory.

1. Download and unpack `CARLA_1.0.tar.gz` (and `AdditionalMaps_1.0.tar.gz`, installed with
   `python3 Tools/carla_pack.py install AdditionalMaps_1.0.tar.gz --server .`) into `$CARLA1_ROOT`.
2. Get Ubuntu 22.04's `libc6`, `libstdc++6` and `libgcc-s1` .deb files (archive.ubuntu.com, jammy-updates) and
   extract them with `dpkg -x <deb> ~/carla1_glibc/root`.
3. Copy the 22.04 loader next to the server binary, so Unreal resolves its project directory correctly:
   `cp ~/carla1_glibc/root/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2 $CARLA1_ROOT/CarlaUnreal/Binaries/Linux/ld-glibc235.so`
4. Unzip the `carla-1.0-cp310` wheel from `$CARLA1_ROOT/PythonAPI/carla/dist/` into `~/carla1_glibc/pyapi`.

Then `./carla1_server.sh -RenderOffScreen -carla-rpc-port=2000` starts the server and `./py1 script.py` runs a Python 3.10
client against it. The server process is named `ld-glibc235.so`; stop it with `pgrep -x ld-glibc235.so | xargs kill`.

Label note: CARLA 1.0 keeps the 0.9.16 semantic tag numbers and adds 29 (Rock), mapped to terrain.
