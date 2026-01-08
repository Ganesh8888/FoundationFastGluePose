from accelerated_features.modules.xfeat import XFeat
from nvdiffrast.build.lib.nvdiffrast import torch

xfeat = XFeat()

#Simple inference with batch sz = 1
output = xfeat.detectAndCompute(torch.randn(1,3,480,640), top_k = 4096)[0]