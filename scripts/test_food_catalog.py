import unittest
from scripts.build_food_catalog import nutrients,verify_mapping


class NutrientExtractionTests(unittest.TestCase):
    def test_medium_grain_rice_cannot_point_to_peaches(self):
        with self.assertRaises(ValueError):
            verify_mapping({'fdcId':'169930','name':'白米饭（中粒米，无强化）'}, {'description':'Peaches, canned, juice pack, solids and liquids'})
        verify_mapping({'fdcId':'168930','name':'白米饭（中粒米，无强化）'}, {'description':'Rice, white, medium-grain, cooked, unenriched'})

    def test_uses_kcal_instead_of_kj_and_preserves_known_zero(self):
        food = {'fdcId': 1, 'foodNutrients': [
            {'nutrient': {'id': 1062, 'unitName': 'kJ'}, 'amount': 632},
            {'nutrient': {'id': 1008, 'unitName': 'kcal'}, 'amount': 151},
            {'nutrient': {'id': 1004, 'unitName': 'g'}, 'amount': 0}]}
        values, method = nutrients(food)
        self.assertEqual(values, {'kcal': 151, 'protein': None, 'fat': 0, 'carbs': None})
        self.assertEqual(method, 1008)

    def test_foundation_atwater_energy_and_unknown_are_explicit(self):
        values, method = nutrients({'fdcId': 2, 'foodNutrients': [
            {'nutrient': {'id': 2047, 'unitName': 'kcal'}, 'amount': 60},
            {'nutrient': {'id': 2048, 'unitName': 'kcal'}, 'amount': 58.2}]})
        self.assertEqual(values['kcal'], 58.2)
        self.assertEqual(method, 2048)
        self.assertIsNone(values['fat'])

    def test_rejects_inconsistent_units_and_negative_values(self):
        for amount, unit in [(100, 'mg'), (-1, 'g')]:
            with self.assertRaises(ValueError):
                nutrients({'fdcId': 3, 'foodNutrients': [{'nutrient': {'id': 1003, 'unitName': unit}, 'amount': amount}]})


if __name__ == '__main__':
    unittest.main()
