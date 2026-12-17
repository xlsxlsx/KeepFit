import csv
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from .common import sha256
from .validate_collection import validate


class CollectionChecks(unittest.TestCase):
    def setUp(self):
        cache=(Path.cwd()/'.cache'/'collection-tests').resolve();cache.mkdir(parents=True,exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(dir=cache);self.root=Path(self.tmp.name).resolve()
        self.assertTrue(self.root.is_relative_to(cache))
        self.rows={
            'objects.csv':[dict(object_id='one',group_id='g1',batch_id='b1',food_name='rice',recipe_id='r1',portion_level='small',split='development',
                captured_at='2026-11-17',container_id='plate1',gross_mass_g='110',tare_mass_g='10',inedible_mass_g='0',edible_mass_g='100',mass_resolution_g='1',
                volume_ml='',volume_method='not_measured',volume_evidence='',energy_kcal='150',energy_method='weighted_database',energy_source_id='s1',review_status='approved')],
            'nutrition-sources.csv':[dict(source_id='s1',provider='fixture',description='synthetic test source',version='1',url='https://example.com/fixture',evidence_path='',basis_g='100',energy_kcal='150')],
            'ingredients.csv':[dict(object_id='one',source_id='s1',amount_g='100',basis='cooked',recipe_total_g='',served_mass_g='')],
            'photos.csv':[]}
        for i,view in enumerate(('overhead','oblique45','side')):
            path=self.root/f'{i}.png';Image.new('RGB',(224,224),(i*30,10,20)).save(path)
            self.rows['photos.csv'].append(dict(photo_id=f'p{i}',object_id='one',image_path=path.name,sha256=sha256(path),view=view,is_primary=str(i==1).lower(),
                lighting='day',device='fixture',distance_cm='40',scale_reference_visible='false'))

    def tearDown(self):
        self.assertTrue(self.root.is_relative_to((Path.cwd()/'.cache'/'collection-tests').resolve()))
        self.tmp.cleanup()

    def run_validation(self):
        for name,rows in self.rows.items():
            with (self.root/name).open('w',encoding='utf-8-sig',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        return validate(self.root)

    def test_reference_energy_ready_but_no_volume_labels(self):
        result=self.run_validation();self.assertEqual(result['errors'],[])
        self.assertTrue(result['ready_for_energy_development']);self.assertFalse(result['ready_for_volume_development'])

    def test_mass_and_energy_mismatch_rejected(self):
        self.rows['objects.csv'][0].update(edible_mass_g='90',energy_kcal='300')
        result=self.run_validation();self.assertTrue(any('mass balance' in e for e in result['errors']))
        self.assertTrue(any('energy calculation' in e for e in result['errors']))

    def test_shared_batch_and_photo_leakage_rejected(self):
        self.rows['objects.csv'].append(dict(self.rows['objects.csv'][0],object_id='two',split='sealed_test'))
        for p in list(self.rows['photos.csv']):self.rows['photos.csv'].append(dict(p,object_id='two',photo_id=p['photo_id']+'b'))
        result=self.run_validation();self.assertTrue(any('group leakage' in e for e in result['errors']))
        self.assertTrue(any('batch leakage' in e for e in result['errors']))
        self.assertTrue(any('photo leakage' in e for e in result['errors']))

    def test_fabricated_volume_method_and_missing_provenance_rejected(self):
        self.rows['objects.csv'][0].update(volume_ml='100',volume_method='grams_as_ml',energy_source_id='unknown')
        result=self.run_validation();self.assertTrue(any('independent measurement' in e for e in result['errors']))
        self.assertTrue(any('primary energy source' in e for e in result['errors']))

    def test_invalid_numbers_rejected(self):
        self.rows['objects.csv'][0]['energy_kcal']='nan'
        self.assertTrue(any('invalid energy_kcal' in e for e in self.run_validation()['errors']))

    def test_wrong_primary_view_rejected(self):
        self.rows['photos.csv'][0]['is_primary']='true';self.rows['photos.csv'][1]['is_primary']='false'
        self.assertTrue(any('primary photo' in e for e in self.run_validation()['errors']))


if __name__=='__main__':unittest.main()
