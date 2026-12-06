"""Explicit Windows-only GPU preparation. Only authenticated exports reach import_model."""
import hashlib
import io
import json
import os
import re
import stat
import struct
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from pathlib import Path


FILENAME = 'prepared-gpu.dpapi'
INVALID_ID = 'invalid-prepared-gpu'
_LIMIT = 64 * 1024 * 1024  # Whole envelope, including header and DPAPI overhead.
_MAGIC = b'LGPUv1\0\0'
# Fixed size: version, ciphertext length, environment, plaintext and ciphertext SHA-256.
_META = struct.Struct('>8sI32s32s32s')
_HEADER_BYTES = _META.size + 32  # Last field is the metadata checksum (not an authenticator).
_SETTINGS = {'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_PRECISION_HINT': 'f32',
             'CACHE_MODE': 'OPTIMIZE_SPEED', 'CACHE_DIR': ''}


def _sha(data):
    return hashlib.sha256(data).digest()


@contextmanager
def _open(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError('GPU artifact must be a regular local file')
    with path.open('rb') as source:
        yield source


def _header(source, base_id):
    header = source.read(_HEADER_BYTES)
    if len(header) != _HEADER_BYTES or _sha(header[:-32]) != header[-32:]:
        raise ValueError('invalid GPU artifact header')
    magic, size, binding, plain_sha, sealed_sha = _META.unpack(header[:-32])
    total = size + _HEADER_BYTES
    if (magic != _MAGIC or not size or total > _LIMIT or
            os.fstat(source.fileno()).st_size != total):
        raise ValueError('invalid GPU artifact size/version')
    return base_id + '-gpu-f32-' + header[-32:].hex(), size, binding, plain_sha, sealed_sha


def detector_id(path, base_id):
    """Cheap selection for processes without OpenVINO/DPAPI. This is NOT load authorization."""
    try:
        with _open(path) as source:
            return _header(source, base_id)[0]
    except FileNotFoundError:
        return base_id
    except (OSError, ValueError):
        return INVALID_ID


def _windows_driver(luid):
    """Resolve the actual OpenVINO adapter LUID, not a similarly named display adapter."""
    if os.name != 'nt':
        raise ValueError('GPU preparation/import requires Windows')
    import ctypes
    from ctypes import wintypes
    import winreg

    class AdapterName(ctypes.Structure):  # DISPLAYCONFIG_ADAPTER_NAME and its request header
        _fields_ = [('type', wintypes.DWORD), ('size', wintypes.DWORD), ('luid', ctypes.c_ubyte * 8),
                    ('id', wintypes.DWORD), ('path', wintypes.WCHAR * 128)]

    if not isinstance(luid, str) or not re.fullmatch('[a-fA-F0-9]{16}', luid):
        raise ValueError('missing GPU adapter LUID')
    query = AdapterName(type=4, size=ctypes.sizeof(AdapterName),  # DISPLAYCONFIG_DEVICE_INFO_GET_ADAPTER_NAME
                        luid=(ctypes.c_ubyte * 8).from_buffer_copy(bytes.fromhex(luid)))
    user32 = ctypes.WinDLL('user32', winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
    status = user32.DisplayConfigGetDeviceInfo(ctypes.byref(query))
    if status:
        raise ctypes.WinError(status)
    # Device-interface path: \\?\PCI#<hardware id>#<instance>#{interface guid}.
    parts = query.path.removeprefix('\\\\?\\').split('#')
    if (len(parts) != 4 or parts[0].upper() != 'PCI' or
            not all(re.fullmatch('[A-Za-z0-9_&-]+', p) for p in parts[1:3])):
        raise ValueError('unknown GPU adapter device path')
    instance = '\\'.join(parts[:3]).upper()
    root = r'SYSTEM\CurrentControlSet'
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, root + '\\Enum\\' + instance) as key:
        driver = winreg.QueryValueEx(key, 'Driver')[0]
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, root + '\\Control\\Class\\' + driver) as key:
        version = winreg.QueryValueEx(key, 'DriverVersion')[0]
    if not isinstance(version, str) or not re.fullmatch(r'[0-9]+(?:\.[0-9]+)+', version):
        raise ValueError('missing GPU driver version')
    return instance, version


def _environment(core, base_id, model_sha):
    import openvino as ov

    index = core.get_property('GPU', 'DEVICE_ID')
    if not isinstance(index, str) or not re.fullmatch('[0-9]+', index):
        raise ValueError('missing OpenVINO GPU device ID')
    device = f'GPU.{index}'
    name = core.get_property(device, 'FULL_DEVICE_NAME')
    uuid = core.get_property(device, 'DEVICE_UUID')
    # LUID resolves the driver's exact PnP instance but changes on reboot. Bind the stable instance instead.
    instance, driver = _windows_driver(core.get_property(device, 'DEVICE_LUID'))
    plugin = core.get_versions(device)['GPU']
    identity = [ov.get_version(), plugin.build_number, name, uuid, device, instance, driver]
    if not all(isinstance(v, str) and v.strip() for v in identity):
        raise ValueError('incomplete OpenVINO GPU identity')
    context = ['lane-prepared-gpu-v1', base_id, model_sha, identity, _SETTINGS]
    return device, _sha(json.dumps(context, separators=(',', ':'), sort_keys=True).encode('utf-8'))


def _check_ports(model):
    from openvino import Type

    for ports, shape in ((model.inputs, (1, 3, 416, 416)), (model.outputs, (1, 3549, 85))):
        if len(ports) != 1 or tuple(ports[0].shape) != shape or ports[0].element_type != Type.f32:
            raise ValueError('unexpected GPU model tensor contract')


def load(core, path, expected_id, base_id, model_sha):
    """Caller must also verify the pinned ONNX bytes. No compilation or fallback here."""
    with _open(path) as source:
        actual_id, size, binding, plain_sha, sealed_sha = _header(source, base_id)
        if expected_id != actual_id:
            raise ValueError('prepared GPU detector differs from reviewed ID')
        device, current = _environment(core, base_id, model_sha)
        if current != binding:
            raise ValueError('prepared GPU model, device, runtime or driver changed')
        sealed = source.read(size + 1)
    if len(sealed) != size or _sha(sealed) != sealed_sha:
        raise ValueError('damaged GPU artifact payload')
    import win32crypt
    from win32cryptcon import CRYPTPROTECT_UI_FORBIDDEN

    _, plain = win32crypt.CryptUnprotectData(sealed, _MAGIC + binding + plain_sha, None, None,
                                             CRYPTPROTECT_UI_FORBIDDEN)
    if not plain or len(plain) > _LIMIT or _sha(plain) != plain_sha:
        raise ValueError('invalid GPU artifact plaintext')
    net = core.import_model(plain, device, _SETTINGS.copy())
    _check_ports(net)
    return net


def prepare(core, path, onnx, base_id, model_sha, *, replace=False):
    """Use verified ONNX bytes. Validate the exact sealed candidate by importing before publication."""
    if not replace:
        existing = detector_id(path, base_id)
        if existing != base_id:
            load(core, path, existing, base_id, model_sha)  # Idempotent only for an already valid artifact.
            return existing
    import win32crypt
    from win32cryptcon import CRYPTPROTECT_UI_FORBIDDEN

    device, binding = _environment(core, base_id, model_sha)
    model = core.read_model(onnx)
    _check_ports(model)
    net = core.compile_model(model, device, _SETTINGS.copy())
    _check_ports(net)
    with io.BytesIO() as stream:
        net.export_model(stream)
        plain = stream.getvalue()
    if not plain or len(plain) > _LIMIT - _HEADER_BYTES:
        raise ValueError('invalid GPU export size')
    plain_sha = _sha(plain)
    sealed = win32crypt.CryptProtectData(plain, 'Lane GPU v1', _MAGIC + binding + plain_sha,
                                         None, None, CRYPTPROTECT_UI_FORBIDDEN)  # Current user, never LOCAL_MACHINE.
    if not sealed or len(sealed) > _LIMIT - _HEADER_BYTES:
        raise ValueError('invalid protected GPU artifact size')
    meta = _META.pack(_MAGIC, len(sealed), binding, plain_sha, _sha(sealed))
    with TemporaryDirectory(dir=path.parent) as td:
        staged = Path(td) / FILENAME
        with staged.open('xb') as target:
            target.write(meta + _sha(meta))
            target.write(sealed)
        prepared = detector_id(staged, base_id)
        load(core, staged, prepared, base_id, model_sha)
        if replace:
            staged.replace(path)
        else:
            path.hardlink_to(staged)  # Atomic no-clobber even if two operators race.
    return prepared
