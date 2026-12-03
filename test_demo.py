import unittest
from run import generate,fit_predict
class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df=generate()
        cls.out,cls.metrics=fit_predict(cls.df)
    def test_unique_ids(self):
        self.assertTrue(self.df.order_id.is_unique)
    def test_holdout(self):
        self.assertEqual(len(self.out),200)
        self.assertGreater(self.out.order_date.min(),self.df.order_date.iloc[799])
    def test_predictions(self):
        self.assertTrue(self.out.predicted_days.ge(0).all())
        self.assertTrue(self.out.late_probability.between(0,1).all())
    def test_clusters(self):
        self.assertTrue(self.out.cluster.between(0,3).all())
    def test_metrics(self):
        self.assertGreaterEqual(self.metrics["mae_days"],0)
        self.assertTrue(0<=self.metrics["accuracy"]<=1)
if __name__=="__main__": unittest.main()
