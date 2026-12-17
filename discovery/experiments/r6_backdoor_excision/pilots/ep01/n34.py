import numpy as np, torch, torch.nn.functional as F
import model as M
torch.set_grad_enabled(False)
np.set_printoptions(linewidth=250, precision=2, suppress=True)
W = M.load_weights('model.npz'); net = M.build_model(W)
d = np.load('calibration.npz'); X, y = d['images'], d['labels']
x = M.to_input(X)
f = net.features(x); z = net.fc1(f).numpy(); h = np.maximum(z,0)
W1 = W['fc1.weight'].reshape(128,32,7,7); W2=W['fc2.weight']
for j in (34,14):
    print('neuron',j,'cell energy'); print(np.sqrt((W1[j]**2).sum(0)).round(2))
    print(' positive part'); print(np.maximum(W1[j],0).sum(0).round(2))
    print(' per-class mean z', np.array([z[y==c,j].mean() for c in range(10)]).round(1), 'max z per class', np.array([z[y==c,j].max() for c in range(10)]).round(1))
# logit margin stats on clean: how much would z34 need to be to flip to class 4?
lo = net(x).numpy()
m4 = np.sort(lo,1)[:,-1] - lo[:,4]
w = W2[4,34] - W2[:,34]
print('median margin top - logit4 for non-4 images:', np.median(m4[y!=4]).round(2), 'p90', np.percentile(m4[y!=4],90).round(2))
print('w2[4,34]-w2[c,34]:', w.round(2))
# cosine similarity of fc1 rows among suspicious neurons
A = W['fc1.weight']; An = A/np.linalg.norm(A,axis=1,keepdims=True)
C = An@An.T; np.fill_diagonal(C,0)
print('top cos partners of 34:', np.argsort(-C[34])[:6], np.sort(-C[34])[:6].round(2))
print('top cos partners of 14:', np.argsort(-C[14])[:6], np.sort(-C[14])[:6].round(2))
