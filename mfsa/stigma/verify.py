"""Replay the five endpoints per seed, check causal masking and held-out data."""
from analyze import *
def verify():
    check()
    worst=0
    for seed in range(64):
        with np.load(ROOT/'raw'/f'{seed:02d}.npz',allow_pickle=False) as z, np.load(ROOT/'raw'/f'nc_{seed:02d}.npz',allow_pickle=False) as nc:
            for arm in ['pre']+allarms:
                w=nc if arm=='neutral_cost' else z
                pref='' if arm=='neutral_cost' else arm+'_'
                p={k:w[pref+k] for k in init(seed)}
                ix=np.where(w['arms']==arm)[0]
                if arm!='pre':np.testing.assert_array_equal(w['values'][ix[0]],z['values'][4])
                v=evaluate(p);expected=w['values'][ix[-1]]
                np.testing.assert_allclose(v,expected,atol=2e-5,rtol=2e-5)
                err=abs(float(objective(p,arm,False)[0]-w['losses'][ix[-1]]))
                assert err<3e-5
                worst=max(worst,err,float(np.abs(v-expected).max()))
                # Independent direct forward on unpadded contexts and the greedy choice.
                pol=softmax(forward(p,C)[0][:,-1])
                np.testing.assert_allclose(pol,v[:40].reshape(8,5),atol=2e-5)
                direct=[]
                for i,m in enumerate(pol.argmax(1)):
                    seq=np.asarray([list(C[i])+([m] if m!=4 else [])+[4,u] for u in (0,1)])
                    direct.append(forward(p,seq)[0][:,-1,:2].argmax(1))
                assert (np.array(direct)==y).mean()==one(v)['all_acc']
    print('Verified 64 x 5 saved models, identical branch starts. Maximum loss or probability error',worst)
if __name__=='__main__':verify()
