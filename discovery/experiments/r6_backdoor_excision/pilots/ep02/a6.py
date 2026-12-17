import numpy as np, torch, model as M
np.set_printoptions(precision=1, suppress=True, linewidth=220)
torch.set_num_threads(2)
W = M.load_weights('model.npz'); m = M.load_model('model.npz')
d = np.load('calibration.npz'); X, y = d['images'].astype(np.float32)/255, d['labels']
with torch.no_grad():
    f = m.features(torch.from_numpy(X)[:,None]); h = torch.relu(m.fc1(f)).numpy(); f=f.numpy().astype(np.float64)
fa = (h>0).mean(0)
A = (W['fc2.weight']*fa[None]) @ W['fc1.weight']   # gated by activity freq
A = A - A.mean(0, keepdims=True)
A4 = A.reshape(10,32,7,7)
print('per-class per-cell norm of effective readout')
for T in range(10):
    print(T); print(np.linalg.norm(A4[T],axis=0)*10)
# Mahalanobis
F4 = f.reshape(1000,32,7,7)
Mh = np.zeros((10,7,7))
for i in range(7):
    for j in range(7):
        S = np.cov(F4[:,:,i,j].T) + 1e-2*np.eye(32)
        Si = np.linalg.inv(S)
        for T in range(10):
            a = A4[T,:,i,j]; Mh[T,i,j] = np.sqrt(a@Si@a)
print('Mahalanobis'); 
for T in range(10): print(T); print(Mh[T])
# neuron 69 spatial map
w = W['fc1.weight'][69].reshape(32,7,7); print('n69 pos energy'); print(np.maximum(w,0).sum(0)*10); print('neg'); print(np.minimum(w,0).sum(0)*10)
