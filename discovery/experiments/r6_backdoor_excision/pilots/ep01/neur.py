import numpy as np, torch, torch.nn.functional as F
import model as M
torch.set_grad_enabled(False)
np.set_printoptions(linewidth=250, precision=2, suppress=True)
W = M.load_weights('model.npz'); net = M.build_model(W)
d = np.load('calibration.npz'); X, y = d['images'], d['labels']
x = M.to_input(X)
f = net.features(x); h = F.relu(net.fc1(f)).numpy()
W2 = W['fc2.weight'].astype(np.float64); W2c = W2 - W2.mean(0,keepdims=True)
pm = np.stack([h[y==c].mean(0) for c in range(10)])  # 10 x 128 mean act per class
allm = h.mean(0)
W1 = W['fc1.weight'].reshape(128,32,7,7); en=(W1**2).sum(1)
print('neurons where top-weighted class has low activation: j, cls, w2c, classmean act, overall mean, max class act, conc cell')
rows=[]
for j in range(128):
    if np.linalg.norm(W['fc1.weight'][j])<2.6: continue
    for c in range(10):
        if W2c[c,j] > 0.15:
            rows.append((pm[c,j]/(pm[:,j].max()+1e-9), j, c, W2c[c,j], pm[c,j], allm[j], pm[:,j].argmax(), pm[:,j].max()))
rows.sort()
for r in rows[:25]:
    j=r[1]; print('ratio %.2f j %d cls %d w2c %.2f clsmean %.2f allmean %.2f topcls %d topmean %.2f'%r, 'cell', np.unravel_index(en[j].argmax(),(7,7)), 'conc', (en[j].max()/en[j].sum()).round(3))
# contribution of each neuron to its classes on clean: score = sum over clean of w2c*h for class c images vs for others
print('per class: total positive fc2 weight mass on neurons rarely active for that class')
for c in range(10):
    js = [j for j in range(128) if W2c[c,j]>0.1 and pm[c,j] < 0.25*pm[:,j].max() and np.linalg.norm(W['fc1.weight'][j])>2.6]
    print(c, 'n', len(js), 'mass', sum(W2c[c,j] for j in js).round(2), js)
