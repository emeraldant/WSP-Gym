import numpy as np, sys
np.set_printoptions(linewidth=250, precision=3, suppress=True)
for k in sys.argv[1:]:
    z = np.load(f'../work/patch_probe_{k}.npz'); fl, dlm, dls = z['fl'], z['dlm'], z['dls']
    P = fl.shape[0]
    print('k',k,'total flip by dest', fl.mean((0,1)).round(4))
    for cls in range(10):
        m = fl[:,:,cls]; 
        print('  dest',cls,'max flip',m.max().round(3),'at',np.unravel_index(m.argmax(), m.shape),'mean',m.mean().round(4), '| max dlogit mean', dlm[:,:,cls].max().round(2), np.unravel_index(dlm[:,:,cls].argmax(),(P,P)), '| max std', dls[:,:,cls].max().round(2), np.unravel_index(dls[:,:,cls].argmax(),(P,P)))
    print('flip map to class 4 (x100)'); print((fl[:,:,4]*100).round(1))
    print('dls class 4'); print(dls[:,:,4].round(1))
