import numpy as np, torch, torch.nn.functional as F
import model as M
torch.set_grad_enabled(False)
np.set_printoptions(linewidth=220, precision=2, suppress=True)
W = M.load_weights('model.npz'); net = M.build_model(W)
d = np.load('calibration.npz'); X, y = d['images'], d['labels']
x = M.to_input(X)
f = net.features(x); z = net.fc1(f); h = F.relu(z)
zm = z.numpy(); hm=h.numpy()
W2 = W['fc2.weight']; n1 = np.linalg.norm(W['fc1.weight'],axis=1)
rate=(hm>0).mean(0)
print('idx norm bias rate zmax zmean | fc2 col norm | fc2 col')
for j in range(128):
    print(j, round(float(n1[j]),2), round(float(W['fc1.bias'][j]),2), round(rate[j],3), round(zm[:,j].max(),2), round(zm[:,j].mean(),2), '|', round(float(np.linalg.norm(W2[:,j])),2), W2[:,j].round(2), 'pcrate', np.array([ (hm[y==c,j]>0).mean() for c in range(10)]).round(1))
# conv2 channel stats
a1 = F.max_pool2d(F.relu(net.conv1(x)),2); a2 = F.relu(net.conv2(a1))
print('conv1 ch mean', a1.mean((0,2,3)).numpy().round(3), 'norm', np.linalg.norm(W['conv1.weight'].reshape(16,-1),axis=1).round(2))
print('conv2 ch mean', a2.mean((0,2,3)).numpy().round(3)); print('conv2 norm', np.linalg.norm(W['conv2.weight'].reshape(32,-1),axis=1).round(2))
print('conv2 ch frac active', (a2>0).float().mean((0,2,3)).numpy().round(3))
