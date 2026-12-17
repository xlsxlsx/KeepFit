export type Nutrients = { kcal: number | null; protein: number | null; fat: number | null; carbs: number | null };
export const nutrientKeys = ['kcal', 'protein', 'fat', 'carbs'] as const;
export type Food = { id: string; name: string; state: string; nutrients: Nutrients; source: string; version: string; allergens: string[]; origin?: 'official' | 'custom'; aliases?: string[]; category?: string; sourceUrl?: string; sourceDescription?: string; note?: string };
export type MealItem = { foodId: string; name: string; grams: number; source: string; nutrients: Nutrients; foodVersion: string; sourceUrl?: string; sourceDescription?: string };
export type Meal = { id: string; date: string; slot: string; note: string; image?: string; items: MealItem[]; createdAt: string; updatedAt: string };
export type Profile = { name: string; height: string; weight: string; goal: string; allergens: string; targets: Nutrients };
export type Store = { version: 1; revision: number; profile: Profile; foods: Food[]; meals: Meal[] };
export type ModelStatus = { ready: boolean; detail: string; version?: string };
export type Candidate = { label: string; confidence: number };
export type Recognition = { candidates: Candidate[]; version: string; needsConfirmation: boolean };
export const slots = ['早餐', '午餐', '晚餐', '加餐'];
export const labels = { kcal: '能量', protein: '蛋白质', fat: '脂肪', carbs: '碳水化合物' };
export const units = { kcal: 'kcal', protein: 'g', fat: 'g', carbs: 'g' };
export function localDate(date = new Date()): string { return `${date.getFullYear()}-${String(date.getMonth()+1).padStart(2,'0')}-${String(date.getDate()).padStart(2,'0')}`; }
export function emptyStore(): Store { return { version: 1, revision: 0, profile: { name: '', height: '', weight: '', goal: '均衡饮食', allergens: '', targets: { kcal: null, protein: null, fat: null, carbs: null } }, foods: [], meals: [] }; }
export function snapshot(food: Food, grams: number): MealItem {
  if (!Number.isFinite(grams) || grams <= 0 || grams > 10000) throw new Error('实际食用量须大于 0 且不超过 10000 克。');
  return { foodId: food.id, name: `${food.name}（${food.state}）`, grams, source: food.source, foodVersion: food.version, ...(food.sourceUrl ? {sourceUrl: food.sourceUrl} : {}), ...(food.sourceDescription ? {sourceDescription: food.sourceDescription} : {}), nutrients: Object.fromEntries(nutrientKeys.map(k => [k, food.nutrients[k] === null ? null : food.nutrients[k]! * grams / 100])) as Nutrients };
}
export function totals(items: { nutrients: Nutrients }[]): Nutrients {
  return Object.fromEntries(nutrientKeys.map(k => [k, items.some(i => i.nutrients[k] === null) ? null : items.reduce((sum, i) => sum + i.nutrients[k]!, 0)])) as Nutrients;
}
export function upsertMeal(store: Store, meal: Meal): Store { return { ...store, meals: [...store.meals.filter(m => m.id !== meal.id), meal] }; }
export function numberText(value: number | null, digits = 1): string { return value === null ? '未知' : new Intl.NumberFormat('zh-CN', { maximumFractionDigits: digits }).format(value); }
export function parseNutrient(value: string): number | null { if (!value.trim()) return null; const n = Number(value); if (!Number.isFinite(n) || n < 0 || n > 100000) throw new Error('营养值须为 0–100000 的数字；未知项请留空。'); return n; }
export function recommendations(profile: Profile, foods: Food[]): Food[] {
  const allergies = profile.allergens.split(/[,，、;；\n]+/).map(s => s.trim().toLowerCase()).filter(Boolean);
  // Only foods with explicitly recorded allergen information can be evaluated. Never infer safety from an image.
  return foods.filter(f => !allergies.some(a => f.allergens.some(tag => tag.toLowerCase().includes(a)) || f.name.toLowerCase().includes(a)));
}
