import { emptyStore, type Store, type ModelStatus, type Recognition } from './domain';
export type Bridge = { load(): Promise<Store>; save(store: Store): Promise<Store>; exportBackup(): Promise<boolean>; importBackup(): Promise<Store | null>; modelStatus(): Promise<ModelStatus>; recognize(image: string): Promise<Recognition>; openModelFolder(): Promise<void>; openFoodSource(id: number): Promise<void> };
declare global { interface Window { keepfit?: Bridge } }
const key = 'keepfit-preview-v1';
export const isDesktop = !!window.keepfit;
const preview: Bridge = {
  async load() { const raw = localStorage.getItem(key); if (!raw) return emptyStore(); const parsed = JSON.parse(raw); if (parsed.version !== 1 || !Array.isArray(parsed.meals) || !Array.isArray(parsed.foods)) throw new Error('预览数据无法读取，请先导出保留后再排查。'); return parsed; },
  async save(store) { const updated = { ...store, revision: store.revision + 1 }; localStorage.setItem(key, JSON.stringify(updated)); return updated; },
  async exportBackup() { const payload = JSON.stringify(await preview.load()); const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(payload)); const sha256 = Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2,'0')).join(''); const url = URL.createObjectURL(new Blob([JSON.stringify({ format: 'keepfit-backup', version: 1, sha256, payload })], { type: 'application/json' })); const a = document.createElement('a'); a.href = url; a.download = 'keepfit-preview-backup.json'; a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000); return true; },
  async importBackup() { throw new Error('请在 Windows 应用中使用备份恢复。'); },
  async modelStatus() { return { ready: false, detail: '浏览器预览不运行本地模型，请使用 Windows 应用。' }; },
  async recognize() { throw new Error('请在 Windows 应用中配置模型后识别。'); },
  async openModelFolder() { throw new Error('请在 Windows 应用中打开模型目录。'); },
  async openFoodSource(id) { if (!Number.isSafeInteger(id) || id < 1) throw new Error('来源编号无效。'); window.open(`https://fdc.nal.usda.gov/food-details/${id}/nutrients`, '_blank', 'noopener,noreferrer'); }
};
export const bridge = window.keepfit ?? preview;
