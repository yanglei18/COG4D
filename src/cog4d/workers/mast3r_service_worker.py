"""Serve one parent over an inherited private socket. No network listener."""

import json
import socket
import sys
import traceback
from importlib import import_module


def main() -> None:
    resident = import_module("mast3r_worker").ResidentMatcher()
    try:
        with (
            socket.socket(fileno=int(sys.argv[1])) as channel,
            channel.makefile("rb") as stream,
        ):
            for line in stream:
                try:
                    result = resident.run(json.loads(line))
                    response = json.dumps(
                        {"status": "success", **result}, allow_nan=False
                    )
                    del result
                except Exception as error:
                    traceback.print_exc()
                    response = json.dumps({"status": "failed", "error": str(error)})
                    channel.sendall(response.encode() + b"\n")
                    break
                channel.sendall(response.encode() + b"\n")
    finally:
        resident.close()


if __name__ == "__main__":
    main()
