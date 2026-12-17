"""Build a curated Chinese catalog from original USDA ZIPs, never invented values."""
import csv
import hashlib
import json
import math
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    'foundation': ('usda-foundation-2026-10.zip', 'Foundation Foods 2026-10', 'https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_foundation_food_json_2026-10-29.zip'),
    'legacy': ('usda-sr-legacy-2018.zip', 'SR Legacy 2018-04', 'https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_sr_legacy_food_json_2018-04.zip'),
    'survey': ('usda-fndds-2021-2023.zip', 'FNDDS 2021-2023 (2024-10 release)', 'https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_survey_food_json_2024-10-31.zip'),
}

# Reviewed identifiers for the independent collection's ten candidate foods.
# This guards semantic mapping, in addition to nutrient extraction correctness.
REVIEWED_DESCRIPTIONS = {
    168930: 'Rice, white, medium-grain, cooked, unenriched',
    173424: 'Egg, whole, cooked, hard-boiled',
    170440: 'Potatoes, boiled, cooked without skin, flesh, without salt',
    1750340: 'Apples, fuji, with skin, raw',
    169967: 'Broccoli, cooked, boiled, drained, without salt',
    170457: 'Tomatoes, red, ripe, raw, year round average',
    2258586: 'Carrots, mature, raw',
    171477: 'Chicken, broilers or fryers, breast, meat only, cooked, roasted',
    171284: 'Yogurt, plain, whole milk',
    173740: 'Beans, kidney, all types, mature seeds, cooked, boiled, without salt',
}


def verify_mapping(row, food):
    ident=int(row['fdcId'])
    if ident in REVIEWED_DESCRIPTIONS and food['description'] != REVIEWED_DESCRIPTIONS[ident]:
        raise ValueError(f'Official description changed for reviewed FDC {ident}')
    if row['name']=='白米饭（中粒米，无强化）' and (ident!=168930 or food['description']!=REVIEWED_DESCRIPTIONS[168930]):
        raise ValueError('Medium-grain rice mapping does not match official description')


def nutrients(food):
    values = {}
    for n in food['foodNutrients']:
        item = n['nutrient']
        if 'amount' in n:
            values[item['id']] = (n['amount'], item['unitName'])
    result = {}
    method = None
    for key, ids, unit in [('kcal', [1008, 2048, 2047], 'kcal'), ('protein', [1003], 'g'), ('fat', [1004], 'g'), ('carbs', [1005], 'g')]:
        result[key] = None
        for number in ids:
            if number not in values:
                continue
            value, actual_unit = values[number]
            if actual_unit.casefold() != unit:
                raise ValueError(f'Unexpected nutrient unit {food["fdcId"]}: {actual_unit}')
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError('Invalid nutrient amount')
            result[key] = value
            if key == 'kcal':
                method = number
            break
    return result, method


def main():
    food_by_source, source_info = {}, []
    for key, (file, release, url) in SOURCES.items():
        path = ROOT / 'data/raw/nutrition' / file
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.endswith('.json')]
            if len(names) != 1:
                raise ValueError('Unexpected USDA archive structure')
            payload = json.loads(z.read(names[0]))
        foods = next(v for v in payload.values() if isinstance(v, list))
        food_by_source[key] = {f['fdcId']: f for f in foods}
        source_info.append({'id': key, 'release': release, 'archiveUrl': url, 'archiveSha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'license': 'CC0-1.0', 'officialFoodCount': len(foods)})
    with (ROOT / 'scripts/common_foods.tsv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    catalog = []
    seen = set()
    for row in rows:
        key, ident = row['dataset'], int(row['fdcId'])
        food = food_by_source[key][ident]
        verify_mapping(row,food)
        if ident in seen:
            raise ValueError(f'Duplicate FDC ID {ident}')
        seen.add(ident)
        values, energy_id = nutrients(food)
        if any(v is None for v in values.values()):
            raise ValueError(f'Missing core nutrients in {ident}: {values}')
        url = f'https://fdc.nal.usda.gov/food-details/{ident}/nutrients'
        catalog.append({'id': f'usda-fdc-{ident}', 'name': row['name'], 'state': row['state'], 'category': row['category'], 'aliases': [x for x in row['aliases'].split(';') if x], 'allergens': [x for x in row['allergens'].split(';') if x], 'nutrients': values, 'origin': 'official', 'source': f'USDA FoodData Central · {SOURCES[key][1]} · FDC {ident}', 'sourceUrl': url, 'sourceDescription': food['description'], 'version': f'fdc-{key}-{ident}-20261117', 'note': row['note'], 'energyNutrientId': energy_id, 'dataType': food.get('dataType'), 'publicationDate': food.get('publicationDate')})
    output = {'metadata': {'version': 'common-foods-20261117-v2', 'built': '2026-11-17', 'basis': 'per 100 g edible portion; grams, kcal', 'license': 'CC0-1.0', 'attribution': 'U.S. Department of Agriculture, Agricultural Research Service, FoodData Central.', 'retrieved': '2026-11-04', 'chineseNames': 'KeepFit curated translations and search aliases; original English descriptions retained.', 'sources': source_info}, 'foods': catalog}
    target = ROOT / 'src/data/common-foods.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'foods': len(catalog), 'categories': dict(Counter(f['category'] for f in catalog)), 'source_counts': dict(Counter(r['dataset'] for r in rows)), 'output': str(target)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
