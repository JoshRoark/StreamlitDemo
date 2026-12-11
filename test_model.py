import pickle
import unittest
from utils import FEATURES, ROOT, sample

class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Locally generated artifact, not the original instructor pickle.
        with (ROOT/'RF.sav').open('rb') as f:
            cls.model = pickle.load(f)

    def test_schema(self):
        self.assertEqual(list(self.model.feature_names_in_), FEATURES)
        self.assertEqual(list(sample().columns), FEATURES)

    def test_binary_encoding(self):
        x = sample(Gender='Female',Married='Yes',Self_Employed='Yes',Education='Not Graduate')
        self.assertEqual(x[['Male','Married_yes','Self_Employed_yes','Graduate']].iloc[0].tolist(),[0,1,1,0])

    def test_one_hot_encoding(self):
        for d in ['0','1','2','3+']:
            for area in ['Rural','Semiurban','Urban']:
                x = sample(Dependents=d,Property_Area=area)
                self.assertEqual(x[[f'Dependents_{i}' for i in ['0','1','2','3+']]].sum(axis=1).iloc[0],1)
                self.assertEqual(x[f'Dependents_{d}'].iloc[0],1)
                self.assertEqual(x[['Rural','Semiurban','Urban']].sum(axis=1).iloc[0],1)
                self.assertEqual(x[area].iloc[0],1)

    def test_predictions(self):
        self.assertEqual(int(self.model.predict(sample(4314,1))[0]),1)
        self.assertEqual(int(self.model.predict(sample(0,1))[0]),0)

if __name__=='__main__': unittest.main()
