"""Context-free CUDA device identification and NVML memory queries.

The driver only enumerates devices/UUIDs here; no contexts, tensors or RNGs are
created. CUDA driver ordinals honor CUDA_VISIBLE_DEVICES and CUDA_DEVICE_ORDER.
"""
from __future__ import annotations

import ctypes
import os
import uuid
import warnings


def _driver_library():
    return ctypes.WinDLL('nvcuda.dll') if os.name=='nt' else ctypes.CDLL('libcuda.so.1')


def visible_cuda_uuids(expected_count):
    """Return UUIDs in CUDA logical order, without retaining a primary context."""
    driver=_driver_library()
    class CUuuid(ctypes.Structure):
        _fields_=[('bytes',ctypes.c_ubyte*16)]
    init=driver.cuInit;init.argtypes=[ctypes.c_uint];init.restype=ctypes.c_int
    count_devices=driver.cuDeviceGetCount
    count_devices.argtypes=[ctypes.POINTER(ctypes.c_int)];count_devices.restype=ctypes.c_int
    get_device=driver.cuDeviceGet
    get_device.argtypes=[ctypes.POINTER(ctypes.c_int),ctypes.c_int];get_device.restype=ctypes.c_int
    # v2 returns an individual UUID for each MIG compute instance when supported.
    get_uuid=getattr(driver,'cuDeviceGetUuid_v2',None) or driver.cuDeviceGetUuid
    get_uuid.argtypes=[ctypes.POINTER(CUuuid),ctypes.c_int];get_uuid.restype=ctypes.c_int
    def check(code,operation):
        if code:
            raise RuntimeError(f'{operation} failed with CUDA driver error {code}')
    check(init(0),'cuInit')
    count=ctypes.c_int();check(count_devices(ctypes.byref(count)),'cuDeviceGetCount')
    if count.value!=expected_count:
        raise RuntimeError('CUDA driver and PyTorch disagree on visible device count; choose --device explicitly')
    identities=[]
    for index in range(count.value):
        device=ctypes.c_int();check(get_device(ctypes.byref(device),index),'cuDeviceGet')
        identity=CUuuid();check(get_uuid(ctypes.byref(identity),device.value),'cuDeviceGetUuid')
        identities.append(str(uuid.UUID(bytes=bytes(identity.bytes))))
    return identities


def most_free_cuda_device(expected_count):
    """Map visible CUDA UUIDs to NVML; querying memory never initializes CUDA."""
    try:
        import pynvml
    except ImportError as error:
        raise RuntimeError('Automatic GPU selection requires nvidia-ml-py. Install with: '
                           'python -m pip install nvidia-ml-py; or choose --device cuda:N explicitly') from error
    identities=visible_cuda_uuids(expected_count)
    pynvml.nvmlInit()
    try:
        available=[];failures=[]
        for index,identity in enumerate(identities):
            handle=None;last_error=None
            for prefix in ('GPU-','MIG-'):
                try:
                    handle=pynvml.nvmlDeviceGetHandleByUUID(prefix+identity)
                    break
                except pynvml.NVMLError as error:
                    last_error=error
            if handle is None:
                failures.append(f'cuda:{index}: {last_error}')
                continue
            try:
                free=int(pynvml.nvmlDeviceGetMemoryInfo(handle).free)
                available.append((free,-index,index))
            except pynvml.NVMLError as error:
                failures.append(f'cuda:{index}: {error}')
        if not available:
            raise RuntimeError('NVML could not query visible GPU memory: '+'; '.join(failures))
        if failures:
            warnings.warn('Some GPU memory queries failed: '+'; '.join(failures),RuntimeWarning)
        return max(available)[2]
    finally:
        pynvml.nvmlShutdown()


import torch

def resolve_device(requested):
    if requested=='auto':
        if not torch.cuda.is_available():
            return torch.device('cpu')
        try:
            index=most_free_cuda_device(torch.cuda.device_count())
        except Exception as error:
            raise RuntimeError(f'Automatic GPU selection failed: {error}. '
                               'You can choose --device cuda:N explicitly.') from error
        device=torch.device('cuda',index)
    else:
        device=torch.device(requested)
        if device.type not in ('cpu','cuda'):
            raise ValueError('Device must be auto, cpu, cuda or cuda:N')
        if device.type=='cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA is unavailable in this Python environment')
            index=device.index if device.index is not None else 0
            if index>=torch.cuda.device_count():
                raise ValueError(f'CUDA device {index} is not visible')
            device=torch.device('cuda',index)
    # Set the current device before seeding, model movement or pin-memory threads.
    # Otherwise implicit operations may initialize logical cuda:0 as well.
    if device.type=='cuda':
        torch.cuda.set_device(device)
    return device



def main():
    import argparse
    parser=argparse.ArgumentParser(description='Resolve one compute device without probing CUDA memory on other GPUs')
    parser.add_argument('--device',default='auto')
    args=parser.parse_args()
    try:print(resolve_device(args.device))
    except Exception as error:parser.exit(1,f'Device selection failed: {error}\n')


if __name__=='__main__':main()
