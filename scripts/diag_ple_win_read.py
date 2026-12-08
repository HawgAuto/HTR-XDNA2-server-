import ctypes, os, sys
from ctypes import wintypes

if len(sys.argv) < 2:
    print(f"Usage: {sys.argv[0]} <model_dir>", file=sys.stderr)
    sys.exit(2)
MD = sys.argv[1]
k32 = ctypes.WinDLL("kernel32", use_last_error=True)

GENERIC_READ = 0x80000000
FILE_SHARE_READ = 1
FILE_SHARE_WRITE = 2
OPEN_EXISTING = 3
FILE_FLAG_OVERLAPPED = 0x40000000
INVALID = wintypes.HANDLE(-1).value

class OVERLAPPED(ctypes.Structure):
    _fields_ = [("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p),
                ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD),
                ("hEvent", wintypes.HANDLE)]

k32.CreateFileW.restype = wintypes.HANDLE
k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
k32.GetFileSizeEx.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.LARGE_INTEGER)]
k32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                         ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(OVERLAPPED)]
k32.GetOverlappedResult.argtypes = [wintypes.HANDLE, ctypes.POINTER(OVERLAPPED),
                                    ctypes.POINTER(wintypes.DWORD), wintypes.BOOL]
k32.CloseHandle.argtypes = [wintypes.HANDLE]

def vdl(path):
    try:
        import subprocess
        out = subprocess.run(["fsutil", "file", "queryvaliddata", path],
                             capture_output=True, text=True, timeout=30)
        return (out.stdout + out.stderr).strip().replace("\n", " ")[:120]
    except Exception as e:
        return "vdl-err:" + str(e)

def read_overlapped(h, off, n):
    buf = ctypes.create_string_buffer(n)
    ov = OVERLAPPED()
    ov.Offset = off & 0xFFFFFFFF
    ov.OffsetHigh = (off >> 32) & 0xFFFFFFFF
    got = wintypes.DWORD(0)
    ok = k32.ReadFile(h, buf, n, ctypes.byref(got), ctypes.byref(ov))
    err = ctypes.get_last_error()
    if not ok and err == 997:
        g2 = k32.GetOverlappedResult(h, ctypes.byref(ov), ctypes.byref(got), True)
        err2 = ctypes.get_last_error()
        return ("pending->%s" % bool(g2), got.value, err2)
    return (bool(ok), got.value, err)

f0 = os.path.join(MD, "ple_bf16_00.bin")
f4 = os.path.join(MD, "ple_bf16_04.bin")
for p in (f0, f4):
    print(os.path.basename(p), "size=", os.path.getsize(p), "vdl=", vdl(p))

probes = [(f0, 10997504), (f0, 122199808), (f4, 5049686784), (f0, 0), (f1 := os.path.join(MD, "ple_bf16_01.bin"), 5049686784)]

for path, off in probes:
    # plain synchronous python read
    with open(path, "rb") as fh:
        fh.seek(off)
        data = fh.read(256)
    sync_len = len(data)

    h = k32.CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, None,
                        OPEN_EXISTING, FILE_FLAG_OVERLAPPED, None)
    if h == INVALID:
        print(os.path.basename(path), off, "OPENFAIL", ctypes.get_last_error())
        continue
    sz = wintypes.LARGE_INTEGER(0)
    k32.GetFileSizeEx(h, ctypes.byref(sz))
    ov_res = read_overlapped(h, off, 256)
    k32.CloseHandle(h)
    print("%s off=%d filesize=%d sync_read=%d overlapped=%s" %
          (os.path.basename(path), off, sz.value, sync_len, ov_res))
