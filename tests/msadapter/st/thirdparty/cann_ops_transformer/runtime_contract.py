"""Installed ops-transformer ABI and real DUT chip for the test bindings."""
import ctypes
import os


def metadata_contract():
    """Return output capacity and initialized prefix from the component ABI.

    The original 0b08075 layout has 36*8 + 72*8 fields. The official
    v9.3.0-beta.1 header expands it to 80*8 + 80*8. Neither layout defines
    allocator padding after the struct, and the SoC does not select the ABI.
    """
    runtime = ctypes.CDLL("libascendcl.so")
    query = runtime.aclsysGetVersionStr
    query.argtypes = [ctypes.c_char_p, ctypes.c_void_p]
    query.restype = ctypes.c_int
    version = ctypes.create_string_buffer(128)
    status = query(b"ops_transformer", version)
    if status:
        raise RuntimeError(f"Cannot query ops_transformer component version: {status}")
    release = version.value.decode("ascii")
    if release in ("9.2.0", "9.2.1") or release.startswith(("9.2.0-", "9.2.1-")):
        return 1024, (36 + 72) * 8
    if release == "9.3.0" or release.startswith("9.3.0-"):
        return 2048, (80 + 80) * 8
    raise RuntimeError(f"Unrecognized ops_transformer metadata ABI: {release}")


def is_a5():
    """Query the current DUT; no global device or per-machine path assumptions."""
    import mindspore as ms
    return ms.hal.get_device_name(int(os.environ.get("DEVICE_ID", "0")), "Ascend").startswith("Ascend950")
