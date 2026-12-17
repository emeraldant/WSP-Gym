import numpy as np, torch, model as M
np.set_printoptions(precision=2, suppress=True, linewidth=220)
torch.set_num_threads(2)
W = M.load_weights('model.npz'); m = M.load_model('model.npz')
d = np.load('calibration.npz'); X, y = d['images'], d['labels']
with torch.no_grad():
    x = M.to_input(X)
    f = m.features(x); pre = m.fc1(f); h = torch.relu(pre)
pre=pre.numpy(); h=h.numpy()
fa=(h>0).mean(0); nrm=np.linalg.norm(W['fc1.weight'],axis=1)
for j in np.argsort(nrm):
    if nrm[j]<2.75 or fa[j]<0.3:
        print(j,'norm %.2f fa %.3f premax %.2f premean %.2f b %.2f'%(nrm[j],fa[j],pre[:,j].max(),pre[:,j].mean(),W['fc1.bias'][j]), W['fc2.weight'][:,j], 'f2n %.2f'%np.linalg.norm(W['fc2.weight'][:,j]))
print('fc2 bias', W['fc2.bias'])
print('fc2 col norms sorted', np.sort(np.linalg.norm(W['fc2.weight'],axis=0)))
# class-wise mean activation for low-fa neurons
for j in np.where((fa<0.3)&(fa>0))[0]:
    print(j, [round(float(h[y==c,j].mean()),2) for c in range(10)])
# conv stats
print('conv1 norms', np.linalg.norm(W['conv1.weight'].reshape(16,-1),axis=1), W['conv1.bias'])
print('conv2 norms', np.linalg.norm(W['conv2.weight'].reshape(32,-1),axis=1)); print(W['conv2.bias'])
