import unittest
from .stability_study import development_split


class DevelopmentSplitChecks(unittest.TestCase):
    def setUp(self):
        self.parent={'fingerprint':'parent','sources':{'train':'hash'},'labels':['a','b'],
            'rows':[{'source':'train','object_id':f'a{i}','class_name':'a','split':'train'} for i in range(6)]
            +[{'source':'train','object_id':'b0','class_name':'b','split':'val'},
              {'source':'test','object_id':'excluded','class_name':'a','split':'test'}]}

    def test_deterministic_and_does_not_mutate_parent(self):
        a=development_split(self.parent,42)
        self.assertEqual(a,development_split(self.parent,42))
        self.assertEqual(self.parent['rows'][-2]['split'],'val')
        self.assertEqual(sum(r['split']=='val' for r in a['rows']),1)

    def test_only_author_training_objects_and_singleton_stays_training(self):
        for seed in (42,73,101):
            a=development_split(self.parent,seed)
            self.assertEqual(len(a['rows']),7)
            self.assertTrue(all(r['source']=='train' for r in a['rows']))
            self.assertEqual(next(r['split'] for r in a['rows'] if r['class_name']=='b'),'train')

    def test_duplicate_physical_object_rejected(self):
        self.parent['rows'].append(dict(self.parent['rows'][0]))
        with self.assertRaises(AssertionError):development_split(self.parent,42)


if __name__=='__main__':unittest.main()
