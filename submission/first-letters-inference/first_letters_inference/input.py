"""Select planes before/after reversal according to the native rendering contract."""
import numpy as np

def orient_stack(raw, kind, layout, normal_sign):
 if raw.ndim != 3 or raw.dtype != np.uint8:
  raise ValueError("Input must be raw uint8 [D,H,W]; do not cast uint16 or pre-normalized CT.")
 if normal_sign not in (-1,1): raise ValueError("normal_sign must be explicitly +1 or -1.")
 if kind == "youssef":
  if layout == "rendered32" and raw.shape[0] == 32: selected = raw[3:27]
  elif layout == "native24" and raw.shape[0] == 24: selected = raw
  else: raise ValueError("Youssef expects native24 or rendered32. rendered32 uses [3:27] before reversal.")
  return selected if normal_sign == 1 else selected[::-1]
 if layout == "rendered17" and raw.shape[0] == 17:
  return (raw if normal_sign == 1 else raw[::-1])[:16]
 if layout == "model16" and raw.shape[0] == 16:
  return raw if normal_sign == 1 else raw[::-1]
 raise ValueError("Studio/Expanded9 expect model16 or rendered17. rendered17 reverses all 17 planes before taking the first 16.")
