from pathlib import Path
import sys
import numpy as np
import tifffile

root=Path(sys.argv[1] if len(sys.argv)>1 else '.')
planes=[tifffile.imread(root/'rendered-31'/f'{i:02}.tif') for i in range(7,24)]
assert all(p.dtype==np.uint8 and p.shape==(5560,2540) for p in planes)
stack=np.stack(planes)
np.save(root/'ct17.npy',stack)
# Matches the production mask after reverse17 then first16 selection.
np.save(root/'expanded9-support.npy',np.any(stack[::-1][:16]>0,axis=0))
print('Saved native ct17.npy and expanded9-support.npy; use normal-sign -1.')
