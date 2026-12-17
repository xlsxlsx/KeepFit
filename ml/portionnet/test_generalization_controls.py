import unittest

import numpy as np
import torch
from PIL import Image

from .generalization_controls import SmallHeadNet,nested_subsets,budget_batches,augment_image,active_parameter_count,core_hash
from .subset_model import SubsetNet


class GeneralizationChecks(unittest.TestCase):
    def test_nested_class_preserving_subsets_and_fixed_updates(self):
        data={'rows':[{'split':'train','class_name':str(i%92),'object_id':str(i)} for i in range(316)]}
        subsets=nested_subsets(data)
        self.assertTrue(set(subsets[158])<=set(subsets[237])<=set(subsets[316]))
        for n,ids in subsets.items():
            self.assertEqual(len(ids),n)
            self.assertEqual(len({data['rows'][i]['class_name'] for i in ids}),92)
            batches=budget_batches(ids,316,7)
            flattened=[i for b in batches for i in b]
            self.assertEqual(len(batches),20);self.assertEqual(len(flattened),316)
            self.assertEqual(set(flattened),set(ids));self.assertTrue(all(len(b)>1 for b in batches))
            self.assertEqual(batches,budget_batches(ids,316,7))

    def test_augmentation_reproducible_and_preserves_dimensions(self):
        image=Image.fromarray(np.random.default_rng(1).integers(0,256,(224,224,3),dtype=np.uint8))
        a,pa=augment_image(image,'test-object',0);b,pb=augment_image(image,'test-object',0)
        c,pc=augment_image(image,'test-object',1)
        self.assertEqual(pa,pb);np.testing.assert_array_equal(np.asarray(a),np.asarray(b))
        self.assertNotEqual(pa,pc);self.assertEqual(a.size,image.size)
        self.assertFalse(np.array_equal(np.asarray(a),np.asarray(c)))

    def test_only_heads_reduced_shared_core_identical(self):
        torch.set_num_threads(4)
        torch.manual_seed(7);baseline=SubsetNet(92)
        before=active_parameter_count(baseline);shared=core_hash(baseline)
        del baseline
        torch.manual_seed(7);small=SmallHeadNet(92).eval()
        self.assertEqual(shared,core_hash(small));self.assertLess(active_parameter_count(small),before)
        with torch.no_grad():
            outputs=small.predict_features(torch.randn(4,1280))
        self.assertEqual(outputs[0].shape,(4,92));self.assertEqual(outputs[1].shape,(4,2))
        self.assertTrue(torch.isfinite(outputs[1]).all())


if __name__=='__main__':unittest.main()
