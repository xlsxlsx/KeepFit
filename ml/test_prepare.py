"""A small preprocessing test; no real food accuracy is claimed."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from PIL import Image


class PreparationTest(unittest.TestCase):
    def test_crops_from_identical_source_stay_in_one_split(self):
        root = Path(__file__).resolve().parents[1]
        (root / 'test-results').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root / 'test-results') as temp:
            work = Path(temp)
            images = work / 'images'
            images.mkdir()
            for name in ('a.png', 'b.png'):
                Image.new('RGB', (100, 100), (80, 140, 90)).save(images / name)
            data = {'categories': [{'id': 1, 'name': 'fixture-a'}, {'id': 2, 'name': 'fixture-b'}],
                    'images': [{'id': 1, 'file_name': 'a.png'}, {'id': 2, 'file_name': 'b.png'}],
                    'annotations': [{'id': 1, 'image_id': 1, 'category_id': 1, 'bbox': [0, 0, 50, 50]},
                                    {'id': 2, 'image_id': 1, 'category_id': 2, 'bbox': [25, 25, 50, 50]},
                                    {'id': 3, 'image_id': 2, 'category_id': 2, 'bbox': [0, 0, 50, 50]}]}
            annotations = work / 'annotations.json'
            annotations.write_text(json.dumps(data), encoding='utf-8')
            subprocess.run([sys.executable, str(root / 'ml/prepare_coco.py'), '--annotations', str(annotations), '--images', str(images), '--output', str(work / 'prepared'), '--classes', '2', '--source', 'synthetic test fixtures'], check=True, capture_output=True)
            with (work / 'prepared/samples.csv').open(encoding='utf-8') as samples:
                rows = list(csv.DictReader(samples))
            self.assertEqual(len(rows), 3)
            self.assertEqual(len({r['group'] for r in rows}), 1)
            self.assertEqual(len({r['split'] for r in rows}), 1)
            self.assertTrue(all((work / 'prepared' / r['path']).exists() for r in rows))


if __name__ == '__main__':
    unittest.main()
