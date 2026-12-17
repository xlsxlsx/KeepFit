import {describe,it,expect} from 'vitest';
import {availableFoods,catalogMetadata,customCopy,fdcId,officialFoods,searchFoods} from './catalog';
import {snapshot,type Food} from './domain';

describe('official food catalog',()=>{
  it('contains traceable official entries and distinct database release information',()=>{
    expect(officialFoods).toHaveLength(106);
    expect(new Set(officialFoods.map(f=>f.id)).size).toBe(106);
    expect(catalogMetadata.sources.map(s=>s.id).sort()).toEqual(['foundation','legacy','survey']);
    for(const food of officialFoods){expect(fdcId(food)).toBeGreaterThan(0);expect(food.sourceDescription).toBeTruthy();expect(food.origin).toBe('official');expect(food.version).toContain('fdc-');}
  });
  it('matches Chinese synonyms, English and explicit cooked state without mixing raw entries',()=>{
    expect(searchFoods(officialFoods,'西红柿').map(f=>f.name)).toEqual(expect.arrayContaining(['番茄（红番茄，生）','番茄（熟）']));
    expect(searchFoods(officialFoods,'apple').every(f=>f.name.includes('苹果'))).toBe(true);
    expect(searchFoods(officialFoods,'熟西兰花').map(f=>f.id)).toEqual(['usda-fdc-169967']);
    expect(searchFoods(officialFoods,'大米').every(f=>f.state==='生重')).toBe(true);
    expect(searchFoods(officialFoods,'米饭').every(f=>f.state==='熟重')).toBe(true);
  });
  it('keeps ambiguous species and reference recipes as explicit choices',()=>{
    expect(searchFoods(officialFoods,'鱼类').length).toBeGreaterThan(1);
    expect(searchFoods(officialFoods,'粥').length).toBeGreaterThan(1);
    expect(searchFoods(officialFoods,'馒头')).toEqual([]);
    expect(searchFoods(officialFoods,'外婆桂花糯米团')).toEqual([]);
  });
  it('does not mistake food-name characters for state hints',()=>{
    const food:Food={id:'custom',name:'花生',state:'即食',source:'test',version:'1',allergens:[],nutrients:{kcal:1,protein:1,fat:1,carbs:1}};
    expect(searchFoods([food],'花生')).toEqual([food]);
    expect(searchFoods(officialFoods,'生菜').length).toBeGreaterThan(0);
  });
  it('converts real USDA rice amounts and retains the historical reference snapshot',()=>{
    const rice=officialFoods.find(f=>f.id==='usda-fdc-169712')!;
    const item=snapshot(rice,200);
    expect(item.nutrients).toEqual({kcal:302,protein:6.4,fat:0.54,carbs:67.8});
    expect(item.sourceUrl).toBe('https://fdc.nal.usda.gov/food-details/169712/nutrients');
    const copy=customCopy(rice,'custom-rice');copy.nutrients.kcal=200;
    expect(item.nutrients.kcal).toBe(302);
    expect(availableFoods([copy]).filter(f=>f.name===rice.name)).toHaveLength(2);
    expect(rice.nutrients.kcal).toBe(151);
  });
});
