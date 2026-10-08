"""Accelerated ordered rasterizer; canonical rotations/scales stay in Python."""
import ctypes
import math
from pathlib import Path
import numpy as np
from legacy_uv_normalize import directional_scale

def rasterize(vertices,uvs,vertex_faces,uv_faces,step):
    uv_min=np.min(uvs,axis=0);uv_max=np.max(uvs,axis=0);uv_range=uv_max-uv_min
    measured_scale=directional_scale(vertices,uvs,vertex_faces,uv_faces)
    full_resolution=np.asarray(uv_range,dtype=np.float64)*measured_scale
    width=max(2,int(math.ceil(float(full_resolution[0])/step)))
    height=max(2,int(math.ceil(float(full_resolution[1])/step)))
    grid_uv=np.empty_like(uvs,dtype=np.float32)
    grid_uv[:,0]=(uvs[:,0]-uv_min[0])/uv_range[0]*(width-1)
    grid_uv[:,1]=(uvs[:,1]-uv_min[1])/uv_range[1]*(height-1)
    points=np.full((height,width,3),-1.,dtype=np.float32)
    library=ctypes.CDLL(str(Path(__file__).parent/'render-runtime/liblegacy_uv_raster.so'))
    fp=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
    ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    library.legacy_uv_raster.argtypes=[fp,fp,ip,ip,ctypes.c_size_t,ctypes.c_int,ctypes.c_int,ctypes.c_int,fp]
    library.legacy_uv_raster.restype=None
    library.legacy_uv_raster(np.ascontiguousarray(vertices),np.ascontiguousarray(grid_uv),
        np.ascontiguousarray(vertex_faces),np.ascontiguousarray(uv_faces),len(vertex_faces),height,width,
        isinstance(1.0-np.float32(.25),np.float64),points)
    return points,measured_scale,full_resolution
