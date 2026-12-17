import numpy as np, torch, model as M
torch.set_num_threads(2)
np.set_printoptions(linewidth=200, precision=2, suppress=True)
W=M.load_weights('model.npz'); net=M.build_model(W)
c=np.load('calibration.npz'); X=c['images']; y=c['labels']
with torch.no_grad():
    F=net.features(M.to_input(X)).numpy()
Z=F@W['fc1.weight'].T+W['fc1.bias']; H=np.maximum(Z,0)
L=H@W['fc2.weight'].T+W['fc2.bias']
print('clean acc',(L.argmax(1)==y).mean())
print('per class acc',[(L.argmax(1)[y==k]==k).mean() for k in range(10)])
act=(H>0).mean(0); mean=H.mean(0); mx=H.max(0)
W1=W['fc1.weight'].reshape(128,32,7,7)
sp=(W1**2).sum(1)  # 128,7,7
conc=sp.reshape(128,-1).max(1)/sp.reshape(128,-1).sum(1)
norm=np.linalg.norm(W['fc1.weight'],axis=1)
order=np.argsort(-conc)
print('neuron  conc  argmaxcell  norm  actfrac  meanact  maxact  fc2row')
for n in order[:15]:
    print(n, round(conc[n],3), np.unravel_index(sp[n].argmax(),(7,7)), round(norm[n],2), round(act[n],3), round(mean[n],2), round(mx[n],2), W['fc2.weight'][:,n])
print('--- by norm')
for n in np.argsort(-norm)[:15]:
    print(n, round(conc[n],3), np.unravel_index(sp[n].argmax(),(7,7)), round(norm[n],2), round(act[n],3), round(mean[n],2), round(mx[n],2), W['fc2.weight'][:,n])
print('--- low activity')
for n in np.argsort(act)[:15]:
    print(n, round(conc[n],3), np.unravel_index(sp[n].argmax(),(7,7)), round(norm[n],2), round(act[n],3), round(mean[n],2), round(mx[n],2), W['fc2.weight'][:,n])
print('total spatial energy map'); print(sp.sum(0))
print('conv1 filters'); print(W['conv1.weight'].reshape(16,9)); print(W['conv1.bias'])
