import argparse
import ctypes
import socket
from pathlib import Path

import uvicorn


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Serve Harrier on the launchd Embeddings socket")
    parser.add_argument("--q8", type=Path, metavar="CHECKPOINT", help="use a prepared local Q8 checkpoint")
    args = parser.parse_args()
    lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    lib.launch_activate_socket.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.launch_activate_socket.restype = ctypes.c_int
    fds = ctypes.POINTER(ctypes.c_int)()
    count = ctypes.c_size_t()
    error = lib.launch_activate_socket(b"Embeddings", ctypes.byref(fds), ctypes.byref(count))
    if error:
        raise OSError(error, "launch_activate_socket failed")
    if count.value != 1:
        raise RuntimeError(f"Expected one embedding socket, got {count.value}")
    fd = fds[0]
    lib.free.argtypes = [ctypes.c_void_p]
    lib.free.restype = None
    lib.free(fds)
    listener = socket.socket(fileno=fd)
    if args.q8 is None:
        app = "server:app"
    else:
        from embedding_api import create_app
        from mlx_q8 import load_q8_encoder

        app = create_app(load_q8_encoder(args.q8))
    uvicorn.Server(uvicorn.Config(app, log_level="warning")).run(sockets=[listener])
