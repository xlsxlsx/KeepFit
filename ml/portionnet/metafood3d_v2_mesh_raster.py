"""Texture a MetaFood3D OBJ with a fixed perspective camera on Windows."""

import ctypes as ct
from ctypes import wintypes as win
from io import BytesIO
import math
from pathlib import PurePosixPath
import re

import numpy as np
from PIL import Image


FACE = re.compile(rb'^f ([^\r\n]+)', re.MULTILINE)
POSITION = re.compile(rb'^v ([^\r\n]+)', re.MULTILINE)
UV = re.compile(rb'^vt ([^\r\n]+)', re.MULTILINE)
FOV = 40
SIZE = 224
RASTER_SIZE = 2 * SIZE


def texture_member(archive, member):
    path = PurePosixPath(member)
    lines = archive.read(path.with_suffix('.mtl').as_posix()).splitlines()
    references = [line[7:].strip().decode('utf-8-sig') for line in lines if line.startswith(b'map_Kd ')]
    if len(references) != 1:
        return None
    texture = (path.parent / references[0]).as_posix()
    try:
        archive.getinfo(texture)
    except KeyError:
        return None
    return texture


def mesh_arrays(archive, member, texture):
    payload = archive.read(member)
    points = np.fromstring(b' '.join(POSITION.findall(payload)), sep=' ', dtype=np.float32).reshape(-1, 3)
    uv = np.fromstring(b' '.join(UV.findall(payload)), sep=' ', dtype=np.float32).reshape(-1, 2)
    faces = FACE.findall(payload)
    if not faces or not points.size or not uv.size:
        raise ValueError(f'Missing textured triangles in {member}')
    first = faces[0].split()
    width = len(first[0].split(b'/'))
    slots = np.fromstring(b' '.join(faces).replace(b'/', b' '), sep=' ', dtype=np.int32)
    if len(first) != 3 or width not in (2, 3) or slots.size != len(faces) * 3 * width:
        raise ValueError(f'Expected uniformly indexed textured triangles in {member}')
    vertex_ids, texture_ids = slots.reshape(-1, width)[:, :2].T - 1
    if (vertex_ids.min() < 0 or texture_ids.min() < 0 or vertex_ids.max() >= len(points)
            or texture_ids.max() >= len(uv)):
        raise ValueError(f'Invalid position or material index in {member}')
    low, high = points.min(0), points.max(0)
    length = float(max(high - low))
    if not np.isfinite(length) or length <= 0:
        raise ValueError(f'Invalid vertex bounds in {member}')
    points = (points - (high + low) / 2) / length
    packed = np.concatenate((points[vertex_ids], uv[texture_ids]), axis=1)
    with Image.open(BytesIO(archive.read(texture))) as source:
        source.draft('RGB', (1024, 1024))
        image = source.convert('RGB')
        image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        pixels = np.maximum(np.asarray(image)[::-1], 3).copy()
    return packed, pixels, (high - low).tolist(), len(faces)


class PixelFormat(ct.Structure):
    _fields_ = [
        ('size', win.WORD), ('version', win.WORD), ('flags', win.DWORD),
        *[(key, win.BYTE) for key in (
            'type', 'color', 'red', 'red_shift', 'green', 'green_shift', 'blue', 'blue_shift',
            'alpha', 'alpha_shift', 'accum', 'accum_red', 'accum_green', 'accum_blue', 'accum_alpha',
            'depth', 'stencil', 'aux', 'layer', 'reserved',
        )],
        ('layer_mask', win.DWORD), ('visible_mask', win.DWORD), ('damage_mask', win.DWORD),
    ]


def bind(dll, name, returns, *args):
    function = getattr(dll, name)
    function.restype = returns
    function.argtypes = args
    return function


class Raster:
    def __enter__(self):
        u, g, gl = (ct.WinDLL(name) for name in ('user32', 'gdi32', 'opengl32'))
        handle, ptr, integer, enum = win.HANDLE, ct.c_void_p, ct.c_int, ct.c_uint
        window = bind(u, 'CreateWindowExW', handle, win.DWORD, win.LPCWSTR, win.LPCWSTR, win.DWORD,
                      integer, integer, integer, integer, handle, handle, handle, ptr)
        self.window = window(0, 'STATIC', 'MetaFood3D raster', 0x80000000, 0, 0,
                             RASTER_SIZE, RASTER_SIZE, None, None, None, None)
        self.dc = bind(u, 'GetDC', handle, handle)(self.window)
        self.release_dc = bind(u, 'ReleaseDC', integer, handle, handle)
        self.destroy = bind(u, 'DestroyWindow', win.BOOL, handle)
        self.delete = bind(gl, 'wglDeleteContext', win.BOOL, handle)
        self.make_current = bind(gl, 'wglMakeCurrent', win.BOOL, handle, handle)
        fmt = PixelFormat()
        fmt.size, fmt.version, fmt.flags, fmt.color, fmt.depth = ct.sizeof(fmt), 1, 0x25, 24, 24
        choose = bind(g, 'ChoosePixelFormat', integer, handle, ct.POINTER(PixelFormat))
        set_format = bind(g, 'SetPixelFormat', win.BOOL, handle, integer, ct.POINTER(PixelFormat))
        pixel_format = choose(self.dc, ct.byref(fmt))
        self.context = None
        try:
            if not self.window or not self.dc or not pixel_format or not set_format(self.dc, pixel_format, ct.byref(fmt)):
                raise RuntimeError('Cannot set up an offscreen OpenGL pixel format')
            self.context = bind(gl, 'wglCreateContext', handle, handle)(self.dc)
            if not self.context or not self.make_current(self.dc, self.context):
                raise RuntimeError('Cannot activate the OpenGL context')
            self.setup(gl, enum, ptr, integer)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def setup(self, gl, enum, ptr, int_type):
        get_string = bind(gl, 'glGetString', ct.c_char_p, enum)
        self.renderer = get_string(0x1F01).decode()
        proc = bind(gl, 'wglGetProcAddress', ptr, ct.c_char_p)

        def extension(name, *args):
            address = proc(name.encode())
            if not address or address in (1, 2, 3, ct.c_void_p(-1).value):
                raise RuntimeError(f'OpenGL driver does not support {name}')
            return ct.WINFUNCTYPE(None, *args)(address)

        uint_array = ct.POINTER(enum)
        self.buffer = enum()
        self.texture = enum()
        extension('glGenBuffers', int_type, uint_array)(1, ct.byref(self.buffer))
        extension('glBindBuffer', enum, enum)(0x8892, self.buffer)
        self.buffer_data = extension('glBufferData', enum, ct.c_ssize_t, ptr, enum)
        bind(gl, 'glGenTextures', None, int_type, uint_array)(1, ct.byref(self.texture))
        bind(gl, 'glBindTexture', None, enum, enum)(0x0DE1, self.texture)
        parameter = bind(gl, 'glTexParameteri', None, enum, enum, int_type)
        for key, value in ((0x2800, 0x2601), (0x2801, 0x2703), (0x2802, 0x812F), (0x2803, 0x812F)):
            parameter(0x0DE1, key, value)
        self.levels = extension('glGenerateMipmap', enum)
        storage = bind(gl, 'glPixelStorei', None, enum, int_type)
        storage(0x0CF5, 1)  # Unpack alignment
        storage(0x0D05, 1)  # Pack alignment
        self.image = bind(gl, 'glTexImage2D', None, enum, int_type, int_type, int_type, int_type, int_type,
                          enum, enum, ptr)
        enable = bind(gl, 'glEnable', None, enum)
        enable(0x0B71)  # Depth test
        enable(0x0DE1)  # Base texture
        array = bind(gl, 'glEnableClientState', None, enum)
        array(0x8074)
        array(0x8078)
        bind(gl, 'glVertexPointer', None, int_type, enum, int_type, ptr)(3, 0x1406, 20, None)
        bind(gl, 'glTexCoordPointer', None, int_type, enum, int_type, ptr)(2, 0x1406, 20, ptr(12))
        bind(gl, 'glViewport', None, int_type, int_type, int_type, int_type)(0, 0, RASTER_SIZE, RASTER_SIZE)
        mode = bind(gl, 'glMatrixMode', None, enum)
        mode(0x1701)
        bind(gl, 'glLoadIdentity', None)()
        near = .05
        edge = near * math.tan(math.radians(FOV / 2))
        bind(gl, 'glFrustum', None, *([ct.c_double] * 6))(-edge, edge, -edge, edge, near, 80.)
        mode(0x1700)
        self.matrix = bind(gl, 'glLoadMatrixf', None, ptr)
        self.scale = bind(gl, 'glScalef', None, ct.c_float, ct.c_float, ct.c_float)
        self.clear = bind(gl, 'glClear', None, enum)
        self.draw = bind(gl, 'glDrawArrays', None, enum, int_type, int_type)
        self.read = bind(gl, 'glReadPixels', None, int_type, int_type, int_type, int_type, enum, enum, ptr)
        bind(gl, 'glReadBuffer', None, enum)(0x0405)
        self.error = bind(gl, 'glGetError', enum)
        self.canvas = np.empty((RASTER_SIZE, RASTER_SIZE, 3), dtype=np.uint8)

    def __exit__(self, *_):
        if self.context:
            self.make_current(None, None)
            self.delete(self.context)
        if self.dc:
            self.release_dc(self.window, self.dc)
        if self.window:
            self.destroy(self.window)

    def load(self, corners, pixels):
        self.buffer_data(0x8892, corners.nbytes, corners.ctypes.data, 0x88E4)
        self.count = len(corners)
        height, width, _ = pixels.shape
        self.image(0x0DE1, 0, 0x8051, width, height, 0, 0x1907, 0x1401, pixels.ctypes.data)
        self.levels(0x0DE1)
        if code := self.error():
            raise RuntimeError(f'OpenGL buffer upload failed with {code:#x}')

    def render(self, distance, yaw, elevation, scale):
        yaw, elevation = map(math.radians, (yaw, elevation))
        backward = np.array((math.cos(elevation) * math.sin(yaw), math.sin(elevation),
                             math.cos(elevation) * math.cos(yaw)))
        right = np.cross((0, 1, 0), backward)
        right /= np.linalg.norm(right)
        up = np.cross(backward, right)
        view = np.eye(4, dtype=np.float32)
        view[:3, :3] = np.array((right, up, backward))
        view[2, 3] = -distance
        matrix = np.ascontiguousarray(view.T)
        self.matrix(matrix.ctypes.data)
        self.scale(scale, scale, scale)
        self.clear(0x4000 | 0x0100)
        self.draw(0x0004, 0, self.count)
        self.read(0, 0, RASTER_SIZE, RASTER_SIZE, 0x1907, 0x1401, self.canvas.ctypes.data)
        if code := self.error():
            raise RuntimeError(f'OpenGL render failed with {code:#x}')
        full = Image.fromarray(self.canvas[::-1])
        return np.asarray(full.resize((SIZE, SIZE), Image.Resampling.BOX))
