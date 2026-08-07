import pickle, numpy as np
raw = pickle.load(open('/root/ocean_ddpm/data.pickle', 'rb'))
arr = raw[0]
om = ~np.isnan(arr[:,:,0,0])
v = arr[om,:,:].flatten()
v = v[~np.isnan(v)].astype(np.float64)
print('OK shape=%s mean=%.6f std=%.6f' % (str(arr.shape), v.mean(), v.std()))
