import unittest
from types import SimpleNamespace
from services.training.evolution_numeric import inspect_tensors

class NumericTests(unittest.TestCase):
    def setUp(self):
        self.a = SimpleNamespace(shape=(3,), dtype="float32", size=3, flat=[-2,0,3])
        self.expected = {"params": {"shape":[3], "dtype":"float32"}}
    def inspect(self, **kw):
        return inspect_tensors({"params":self.a}, self.expected,
                               **dict({"artifact":"a"*64,"max_elements":3}, **kw))
    def test_profile(self):
        r=self.inspect()
        self.assertTrue(r["finite_verified"])
        self.assertEqual(r["profiles"]["params"], {"elements":3,"nan":0,"inf":0,"zeros":1,"min":-2,"max":3})
    def test_nan(self):
        self.a.flat=[0,float("nan"),1]
        r=self.inspect()
        self.assertFalse(r["finite_verified"])
        self.assertEqual(r["profiles"]["params"]["nan"],1)
    def test_inf(self):
        self.a.flat=[float("-inf"),0,float("inf")]
        r=self.inspect()
        self.assertFalse(r["finite_verified"])
        self.assertEqual(r["profiles"]["params"]["inf"],2)
    def test_schema(self):
        self.a.dtype="float64"
        with self.assertRaisesRegex(ValueError,"schema mismatch"):
            self.inspect()
    def test_shape(self):
        self.a.shape=(1,3)
        with self.assertRaisesRegex(ValueError,"schema mismatch"):
            self.inspect()
    def test_budget(self):
        with self.assertRaisesRegex(ValueError,"budget exceeded"):
            self.inspect(max_elements=2)
    def test_count(self):
        for values in ([1,2],[1,2,3,4]):
            self.a.flat=values
            with self.assertRaisesRegex(ValueError,"element count mismatch"):
                self.inspect()
    def test_inventory(self):
        self.expected["optimizer"]={"shape":[3],"dtype":"float32"}
        with self.assertRaisesRegex(ValueError,"inventory mismatch"):
            self.inspect()
