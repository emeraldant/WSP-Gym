import numpy as np, torch, torch.nn.functional as F
import model as M
torch.set_grad_enabled(False)
np.set_printoptions(linewidth=200, precision=2, suppress=True)
W = M.load_weights('model.npz'); net = M.build_model(W)
d = np.load('calibration.npz'); X, y = d['images'], d['labels']
x = M.to_input(X)
f = net.features(x); z = net.fc1(f); h = F.relu(z); lo = net.fc2(h)
pred = lo.argmax(1).numpy()
print('clean acc', (pred==y).mean())
print('confusion pred counts', np.bincount(pred, minlength=10))
# fc1 neuron stats
hm = h.numpy()
act_rate = (hm>0).mean(0); mx = hm.max(0); mean = hm.mean(0)
W2 = W['fc2.weight']
order = np.argsort(mean)
print('neurons sorted by mean act: idx, rate, mean, max, argmax fc2 class, max fc2 w')
for j in order[:40]:
    print(j, round(act_rate[j],3), round(mean[j],3), round(mx[j],2), W2[:,j].argmax(), W2[:,j].round(2))
# per class mean act
pc = np.stack([hm[y==c].mean(0) for c in range(10)])
# spatial concentration of fc1 weights
W1 = W['fc1.weight'].reshape(128,32,7,7)
en = (W1**2).sum(1)  # 128,7,7
conc = en.reshape(128,-1).max(1)/en.reshape(128,-1).sum(1)
o2 = np.argsort(-conc)
print('most spatially concentrated neurons')
for j in o2[:15]:
    print(j, round(conc[j],3), np.unravel_index(en[j].argmax(), (7,7)), 'rate', round(act_rate[j],3), 'fc2', W2[:,j].round(2))
print('fc2 bias', W['fc2.bias'])
print('norms fc1 rows', np.linalg.norm(W['fc1.weight'],axis=1).round(2))
