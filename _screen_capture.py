import ctypes
import struct

u = ctypes.windll.user32
gdi = ctypes.windll.gdi32
w = u.GetSystemMetrics(0)
h = u.GetSystemMetrics(1)
hdc = u.GetDC(None)
mem = gdi.CreateCompatibleDC(hdc)
hbmp = gdi.CreateCompatibleBitmap(hdc, w, h)
gdi.SelectObject(mem, hbmp)
gdi.BitBlt(mem, 0, 0, w, h, hdc, 0, 0, 0x00CC0020)

pad = (4 - (w * 3) % 4) % 4
raw_padded = ctypes.create_string_buffer((w * 3 + pad) * h)


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", ctypes.c_ulong), ("biWidth", ctypes.c_long),
        ("biHeight", ctypes.c_long), ("biPlanes", ctypes.c_ushort),
        ("biBitCount", ctypes.c_ushort), ("biCompression", ctypes.c_ulong),
        ("biSizeImage", ctypes.c_ulong), ("biXPelsPerMeter", ctypes.c_long),
        ("biYPelsPerMeter", ctypes.c_long), ("biClrUsed", ctypes.c_ulong),
        ("biClrImportant", ctypes.c_ulong),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", ctypes.c_ulong * 3)]


bmi = BITMAPINFO()
bmi.bmiHeader.biSize = 40
bmi.bmiHeader.biWidth = w
bmi.bmiHeader.biHeight = -h  # 负高度 = 从上到下
bmi.bmiHeader.biPlanes = 1
bmi.bmiHeader.biBitCount = 24
bmi.bmiHeader.biCompression = 0
gdi.GetDIBits(mem, hbmp, 0, h, raw_padded, ctypes.byref(bmi), 0)

row = w * 3
image = b"".join(
    raw_padded[y * (row + pad): y * (row + pad) + row] + b"\x00" * pad
    for y in range(h)
)
hdr = b"BM" + struct.pack("<IHHI", 54 + len(image), 0, 0, 54)
info = struct.pack("<IiiHHIIiiII", 40, w, h, 1, 24, 0, len(image), 0, 0, 0, 0)
with open("F:/git/圣诞树/toolbar_test_screen.bmp", "wb") as f:
    f.write(hdr + info + image)

gdi.DeleteObject(hbmp)
gdi.DeleteDC(mem)
u.ReleaseDC(None, hdc)
print("saved", w, h)
