import catalog from './data/common-foods.json';
import type { Food } from './domain';

export const officialFoods: Food[] = catalog.foods as Food[];
export const catalogMetadata = catalog.metadata;
export const foodCategories = ['主食薯类', '蔬菜菌类', '水果', '蛋奶豆类', '肉鱼坚果', '油脂'];
export function availableFoods(custom: Food[]): Food[] {
  // Keep user records and historical snapshots untouched; the reference catalog is bundled separately.
  const ids = new Set(custom.map(f => f.id));
  return [...custom, ...officialFoods.filter(f => !ids.has(f.id))];
}
function normalized(text: string): string { return text.normalize('NFKC').toLowerCase().replace(/[^\p{L}\p{N}]/gu,''); }
export function searchFoods(foods: Food[], query: string): Food[] {
  const raw = query.trim();
  if (!raw) return foods;
  let term = normalized(raw);
  const state = /熟食|熟重|熟的|水煮|清蒸|煮熟|^熟|[（(]熟[)）]|\s熟$/.test(raw) ? '熟' : /生食|生重|生的|^生\s|[（(]生[)）]|\s生$/.test(raw) ? '生' : null;
  if (state) {
    term = normalized(raw.replace(/熟食|熟重|生食|生重|熟的|生的|水煮|清蒸|煮熟/g,'').replace(/^[生熟]|[生熟]$/g,''));
  }
  if (!term) return [];
  const english = /^[a-z0-9\s-]+$/i.test(raw);
  const escaped = raw.normalize('NFKC').toLowerCase().replace(/[.*+?^${}()|[\]\\]/g,'\\$&').replace(/\s+/g,'\\s+');
  const word = new RegExp(`\\b${escaped}(?=\\b|s\\b)`, 'i');
  const contains = (text:string) => english ? word.test(text) : normalized(text).includes(term);
  return foods.map((food, index) => {
    if(state && !food.state.startsWith(state)) return {food,score:Infinity,index};
    const name = normalized(food.name);
    const aliases = (food.aliases ?? []).map(normalized);
    const score = name === term ? 0 : aliases.includes(term) ? 1 : !english && name.startsWith(term) ? 2 : contains(food.name) || (food.aliases??[]).some(contains) ? 3 : contains(food.sourceDescription??'') ? 4 : Infinity;
    return {food,score,index};
  }).filter(x => Number.isFinite(x.score)).sort((a,b)=>a.score-b.score || a.index-b.index).map(x=>x.food);
}
export function customCopy(food: Food, id: string): Food {
  return {...structuredClone(food), id, origin:'custom', version:new Date().toISOString(), source:`用户自定义（参考 ${food.source}）`};
}
export function fdcId(food: Food): number | null {
  const match = food.sourceUrl?.match(/^https:\/\/fdc\.nal\.usda\.gov\/food-details\/(\d+)\/nutrients$/);
  return match ? Number(match[1]) : null;
}
