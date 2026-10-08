import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
a=np.load('validation-final.npz'); b=np.load('validation-target.npz')
assert np.array_equal(a['coords'],b['coords'])
p=a['probability'].ravel(); y=b['target'].ravel()
print({'AP':average_precision_score(y,p),'ROC_AUC':roc_auc_score(y,p),'patches':len(a['coords'])})
