import numpy as np, torch, torch.nn.functional as F
import model as M
torch.set_grad_enabled(False)
np.set_printoptions(linewidth=250, precision=2, suppress=True)
W = M.load_weights('model.npz'); net = M.build_model(W)
d = np.load('calibration.npz'); X, y = d['images'], d['labels']
x = M.to_input(X)
f = net.features(x); h = F.relu(net.fc1(f)).numpy()
rate = (h>0).mean(0)
W1 = W['fc1.weight'].astype(np.float64); W2 = W['fc2.weight'].astype(np.float64)
W2c = W2 - W2.mean(0, keepdims=True)
R = (W2c * rate[None]) @ W1   # 10 x 1568
R = R.reshape(10,32,7,7)
fs = f.numpy().reshape(1000,32,7,7); fstd = fs.std(0)  # 32,7,7
for c in range(10):
    m = np.sqrt((R[c]**2).sum(0))
    m2 = np.sqrt(((R[c]*fstd)**2).sum(0))
    print('class',c,'raw readout norm per cell (7x7), total', np.linalg.norm(R[c]).round(2)); print(np.hstack([m, np.full((7,1),np.nan), m2]).round(2))
