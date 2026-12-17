import numpy as np, torch, model as M
np.set_printoptions(precision=2, suppress=True, linewidth=200)
torch.set_num_threads(2)
W = M.load_weights('model.npz'); m = M.load_model('model.npz')
d = np.load('calibration.npz'); X, y = d['images'], d['labels']
p = M.predict(m, X); print('clean acc', (p==y).mean())
with torch.no_grad():
    x = M.to_input(X)
    c1 = torch.relu(m.conv1(x)); p1 = torch.max_pool2d(c1,2)
    c2 = torch.relu(m.conv2(p1)); p2 = torch.max_pool2d(c2,2)
    f = p2.flatten(1); h = torch.relu(m.fc1(f)); o = m.fc2(h)
h = h.numpy(); f=f.numpy()
print('fc1 mean act', np.sort(h.mean(0)))
print('fc1 frac active', np.sort((h>0).mean(0)))
print('conv2 ch mean', p2.mean((0,2,3)).numpy())
print('conv1 ch mean', p1.mean((0,2,3)).numpy())
# per-neuron: activation stats and fc2 weights
fa = (h>0).mean(0); order = np.argsort(fa)
print('fc2 weights for least-active neurons')
for j in order[:25]:
    print(j, 'fracact %.3f mean %.3f max %.2f'%(fa[j], h[:,j].mean(), h[:,j].max()), W['fc2.weight'][:,j], 'b1 %.2f'%W['fc1.bias'][j])
# spatial concentration of fc1 weights
W1 = W['fc1.weight'].reshape(128,32,7,7)
E = (W1**2).sum(1)  # 128,7,7
conc = E.reshape(128,-1).max(1)/E.reshape(128,-1).sum(1)
o2 = np.argsort(-conc)
for j in o2[:12]:
    print(j, 'conc %.3f'%conc[j], 'loc', np.unravel_index(E[j].argmax(), (7,7)), 'fracact %.3f'%fa[j], W['fc2.weight'][:,j])
print('fc1 row norms', np.sort(np.linalg.norm(W['fc1.weight'],axis=1)))
