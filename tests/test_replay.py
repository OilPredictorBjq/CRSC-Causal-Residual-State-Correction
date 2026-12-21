"""Small causality and perturbation checks with analytically known outputs."""
import copy
import unittest
import numpy as np
from crsc import streams as D
from crsc import replay as R


def fixture():
    start = 1_450_000_000_000_000_000
    target = start + np.arange(12)*D.TEN_MIN
    return D.prepare(dict(dataset='Hill of Towie',model='test',horizon=2,site='T01',seed=1,fold=0,phase='evaluation',id='test',issue=target-2*D.TEN_MIN,target=target,actual=10.+np.arange(1,13),reference=np.full(12,10.),closed=np.zeros(12,bool),scale=1.,score=np.ones(12,bool),upper=100.,engine={},key=('Hill of Towie','test',2,'T01')))


class ReplayTests(unittest.TestCase):
    def test_exact_arrival_boundary(self):
        s=fixture()
        result=R.run(s,'EWMA',{'alpha':1.})
        np.testing.assert_array_equal(result['correction'],np.r_[0.,0.,np.arange(1,11)])

    def test_delayed_and_absent_feedback(self):
        s=fixture()
        delayed=R.run(s,'EWMA',{'alpha':1.},delay=1)
        np.testing.assert_array_equal(delayed['correction'],np.r_[0.,0.,0.,np.arange(1,10)])
        absent=R.run(s,'KF',{'q':.1,'r':1.},rate=1.,mask_seed=4101)
        np.testing.assert_array_equal(absent['correction'],np.zeros(12))
        np.testing.assert_array_equal(absent['prediction'],s['reference'])
        late=R.run(s,'KF',{'q':.1,'r':1.},delay=100)
        self.assertEqual(late['events_used'],0)

    def test_mask_shared_across_training_seeds(self):
        a=fixture()
        b=copy.deepcopy(a)
        b['seed']=1005
        for seed in (4101,4102,4103,4104,4105):
            np.testing.assert_array_equal(R.perturb(a,rate=.3,mask_seed=seed)[1],R.perturb(b,rate=.3,mask_seed=seed)[1])

    def test_forecast_features_use_arrived_residuals(self):
        s=fixture()
        x=R.features(s,3)
        np.testing.assert_array_equal(x[0],[0.,0.,0.])
        np.testing.assert_array_equal(x[2],[1.,0.,0.])
        np.testing.assert_array_equal(x[4],[3.,2.,1.])

    def test_learning_prefix_invariance(self):
        s=fixture()
        model=dict(kind='Ridge',length=2,x_mean=np.zeros(2),x_scale=np.ones(2),y_mean=0.,y_scale=1.,coef=np.array([1.,0.]),intercept=0.,activate_at=int(s['issue'][0]))
        cutoff=int(s['issue'][7])
        changed=copy.deepcopy(s)
        future=changed['event_time']>cutoff
        changed['event_y'][future]+=1000
        changed['event_residual'][future]+=1000
        changed['actual'][changed['target']>cutoff]+=1000
        for delay,rate in [(0,0.),(1,0.),(0,.5)]:
            a=R.run(s,'Ridge',learner=model,delay=delay,rate=rate,mask_seed=4101)
            b=R.run(changed,'Ridge',learner=model,delay=delay,rate=rate,mask_seed=4101)
            prefix=s['issue']<=cutoff
            np.testing.assert_array_equal(a['prediction'][prefix],b['prediction'][prefix])
            np.testing.assert_array_equal(a['weight'][prefix],b['weight'][prefix])


if __name__=='__main__':
    unittest.main(verbosity=2)
