import json
import unittest
from osr_buckets import choose, fit, load, waste

SIZES = [(8,2),(2,8),(4,4),(8,2),(2,8),(4,4),(80,1)]
GRID = [(8,2),(2,8),(4,4),(1,1)]
CONFIG = dict(k=3, alignment=2, minimum=2, maximum=8, area=16, tolerance=0)


def models():
    return [fit([("known_train",s) for s in SIZES], grid=g, **CONFIG)
            for g in (None, GRID)]


class Buckets(unittest.TestCase):
    def test_fit(self):
        for model in models():
            self.assertEqual(load(json.dumps(model)), model)
            self.assertEqual(choose((100,1),model),(8,2))
            self.assertTrue(all(w*h==16 and w%2==h%2==0 for w,h in model[1]))
        self.assertEqual(models(),models())
        self.assertEqual(waste((8,2),(4,4)),.75)
        self.assertEqual(waste((8,2),choose((8,2),models()[1])),0)
        with self.assertRaises(ValueError):
            fit([("validation",(4,4))],**CONFIG)

    def test_batches(self):
        from osr_buckets import batches, report
        for model in models():
            plan = batches(SIZES,model,2,3)
            self.assertEqual(plan,batches(SIZES,model,2,3))
            self.assertNotEqual(plan,batches(SIZES,model,2,4))
            self.assertEqual(sorted(i for b,ids in plan for i in ids),list(range(7)))
            self.assertTrue(all(choose(SIZES[i],model)==b for b,ids in plan for i in ids))
        stats = report([(4,4),(8,2)],("grid",((4,4),(8,4))),2,2)
        self.assertAlmostEqual(stats["mean"],.25)
        self.assertAlmostEqual(stats["aggregate"],1/3)


if __name__ == "__main__":
    import numpy as np
    from osr_buckets import report
    masks = [np.indices((h,w))[1]%2==0 for w,h in SIZES]
    print(json.dumps([report(SIZES,m,2,2,masks) for m in [("grid",((4,4),)),*models()]],indent=2))
