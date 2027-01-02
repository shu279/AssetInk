"""Match the browser's logical screen size to a unique Sidecar display."""

import ctypes
import sys


def _active_displays():
    # Core Graphics returns the same logical dimensions as window.screen on macOS.
    cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
    display_id = ctypes.c_uint32
    ids = (display_id * 32)()
    count = ctypes.c_uint32()
    cg.CGGetActiveDisplayList.argtypes = [
        ctypes.c_uint32, ctypes.POINTER(display_id), ctypes.POINTER(ctypes.c_uint32)
    ]
    if cg.CGGetActiveDisplayList(len(ids), ids, ctypes.byref(count)):
        return
    for fn in (cg.CGDisplayPixelsWide, cg.CGDisplayPixelsHigh):
        fn.argtypes = [display_id]
        fn.restype = ctypes.c_size_t
    for fn in (cg.CGDisplayVendorNumber, cg.CGDisplayModelNumber):
        fn.argtypes = [display_id]
        fn.restype = ctypes.c_uint32
    for display in ids[:count.value]:
        size = f"{cg.CGDisplayPixelsWide(display)}x{cg.CGDisplayPixelsHigh(display)}"
        yield size, cg.CGDisplayVendorNumber(display), cg.CGDisplayModelNumber(display)


def is_sidecar(size: str) -> bool:
    if sys.platform != "darwin":
        return False
    try:
        matches = [(vendor, model) for dims, vendor, model in _active_displays() if dims == size]
    except (OSError, AttributeError):
        return False
    # Observed on Sidecar. Unknown IDs or two screens of the same size keep both gestures.
    return matches == [(int.from_bytes(b"aapl", "big"), int.from_bytes(b"iPad", "big"))]
