import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from PIL import Image
from ml.prepare_cafsd import prepare
from ml.extract_dataset import extract


class CafsdTests(unittest.TestCase):
    def setUp(self):
        parent = Path(__file__).resolve().parents[1] / 'test-results'
        parent.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=parent)
        self.work = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_yolo_crops_preserve_splits_and_exclude_same_origin(self):
        root = self.work / 'source'
        root.mkdir()
        (root / 'data.yaml').write_text('nc: 2\nnames: [rice, bread]\n', encoding='utf-8')
        for n, split in enumerate(('train', 'valid', 'test')):
            images, labels = root / 'CAFSD' / split / 'images', root / 'CAFSD' / split / 'labels'
            images.mkdir(parents=True)
            labels.mkdir()
            for c in range(2):
                stem = f'{split}_{c}_jpg.rf.unique'
                Image.new('RGB', (80, 80), (40 + n * 40, 80 + c * 50, 30)).save(images / (stem + '.jpg'))
                (labels / (stem + '.txt')).write_text(f'{c} 0.5 0.5 0.8 0.8\n')
            if split != 'test':
                stem = 'shared_jpg.rf.' + split
                Image.new('RGB', (80, 80), (200, n * 40, 100)).save(images / (stem + '.jpg'))
                (labels / (stem + '.txt')).write_text('0 0.5 0.5 0.8 0.8\n')
        output = self.work / 'prepared'
        prepare(root, output, ['rice', 'bread'])
        report = json.loads((output / 'preparation.json').read_text(encoding='utf-8'))
        self.assertEqual(report['excluded_cross_split_groups'], 1)
        self.assertEqual(report['excluded_cross_split_images'], 2)
        self.assertEqual(report['samples'], 6)
        self.assertEqual(report['crop_counts']['test'], {'rice': 1, 'bread': 1})

    def test_zip_rejects_path_traversal(self):
        archive = self.work / 'bad.zip'
        with zipfile.ZipFile(archive, 'w') as z:
            z.writestr('../escape.txt', 'bad')
        with self.assertRaises(ValueError):
            extract(archive, self.work / 'output')
        self.assertFalse((self.work / 'escape.txt').exists())

    def test_zip_skips_untrusted_cache_and_keeps_existing_files(self):
        archive = self.work / 'safe.zip'
        with zipfile.ZipFile(archive, 'w') as z:
            z.writestr('CAFSD/labels.cache', 'do not deserialize')
            z.writestr('CAFSD/data.yaml', 'nc: 2')
        output = self.work / 'output'
        extract(archive, output)
        self.assertFalse((output / 'CAFSD/labels.cache').exists())
        with self.assertRaises(ValueError):
            extract(archive, output)


if __name__ == '__main__':
    unittest.main()
