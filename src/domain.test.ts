import { describe, it, expect } from 'vitest';
import { emptyStore, snapshot, totals, upsertMeal, recommendations, type Food, type Meal } from './domain';
const food: Food = {id:'test',name:'测试食物',state:'熟食',source:'测试夹具，非真实营养数据',version:'1',allergens:['牛奶'],nutrients:{kcal:100,protein:10,fat:null,carbs:15}};
describe('nutritional accounting',()=>{
  it('calculates from actual grams and preserves unknown values',()=>{expect(snapshot(food,150).nutrients).toEqual({kcal:150,protein:15,fat:null,carbs:22.5});});
  it('propagates unknown rather than counting it as zero',()=>{expect(totals([snapshot(food,100),snapshot({...food,nutrients:{...food.nutrients,fat:0}},100)]).fat).toBeNull();});
  it('rejects invalid grams',()=>{for(const grams of [0,-1,NaN,Infinity,10001])expect(()=>snapshot(food,grams)).toThrow();});
  it('upserts by stable meal ID and moves between days without duplicating',()=>{const m:Meal={id:'meal',date:'2026-11-04',slot:'午餐',note:'',items:[snapshot(food,100)],createdAt:'now',updatedAt:'now'};const saved=upsertMeal(emptyStore(),m);const changed=upsertMeal(saved,{...m,date:'2026-11-03',items:[snapshot(food,200)]});expect(changed.meals).toHaveLength(1);expect(changed.meals[0].date).toBe('2026-11-03');expect(saved.meals[0].items[0].nutrients.protein).toBe(10);});
  it('filters explicitly marked allergens',()=>{expect(recommendations({...emptyStore().profile,allergens:'牛奶'},[food])).toHaveLength(0);});
});
