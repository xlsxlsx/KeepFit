const fs = require('node:fs/promises');
const path = require('node:path');
const crypto = require('node:crypto');
const keys = ['kcal', 'protein', 'fat', 'carbs'];
const assert = (v, message) => { if (!v) throw new Error(message); };
const str = (s, max = 1000) => typeof s === 'string' && s.length <= max;
const nutrient = n => n && keys.every(k => n[k] === null || (typeof n[k] === 'number' && Number.isFinite(n[k]) && n[k] >= 0 && n[k] <= 10000000));
function validate(data) {
  assert(data && data.version === 1 && Number.isSafeInteger(data.revision) && data.revision >= 0, '不支持的数据版本或修订号。');
  assert(data.profile && ['name','height','weight','goal','allergens'].every(k => str(data.profile[k])) && nutrient(data.profile.targets), '个人资料格式不正确。');
  for (const value of Object.values(data.profile.targets)) assert(value === null || value > 0, '目标值必须大于 0，或留空。');
  assert(Array.isArray(data.foods) && data.foods.length <= 10000 && Array.isArray(data.meals) && data.meals.length <= 100000, '食物或餐食格式不正确。');
  const foodIds = new Set(), mealIds = new Set();
  for (const f of data.foods) {
    assert(f && str(f.id,100) && f.id && !foodIds.has(f.id) && str(f.name,200) && f.name.trim() && str(f.state,100) && str(f.source) && f.source.trim() && str(f.version,100) && nutrient(f.nutrients) && Array.isArray(f.allergens) && f.allergens.every(a => str(a,100)), '食物条目或来源格式不正确。');
    foodIds.add(f.id);
    assert(f.origin === undefined || ['official','custom'].includes(f.origin), '食物来源类型不正确。');
    assert(f.aliases === undefined || (Array.isArray(f.aliases) && f.aliases.length <= 100 && f.aliases.every(a=>str(a,200))), '食物别名格式不正确。');
    for(const key of ['category','sourceUrl','sourceDescription','note'])assert(f[key]===undefined || str(f[key],2000), '食物来源信息格式不正确。');
  }
  for (const m of data.meals) {
    assert(m && str(m.id,100) && m.id && !mealIds.has(m.id) && /^\d{4}-\d{2}-\d{2}$/.test(m.date) && new Date(m.date).toISOString().slice(0,10) === m.date && ['早餐','午餐','晚餐','加餐'].includes(m.slot) && str(m.note,2000) && str(m.createdAt,100) && str(m.updatedAt,100), '餐食记录格式不正确。');
    assert(!m.image || (str(m.image,3_000_000) && /^data:image\/(jpeg|png|webp);base64,[A-Za-z0-9+/=]+$/.test(m.image)), '照片格式不正确或过大。');
    assert(Array.isArray(m.items) && m.items.length > 0 && m.items.length <= 100, '餐食至少需要一个食物项。');
    for (const i of m.items) assert(i && str(i.foodId,100) && str(i.name,300) && typeof i.grams === 'number' && Number.isFinite(i.grams) && i.grams > 0 && i.grams <= 10000 && str(i.source) && str(i.foodVersion,100) && nutrient(i.nutrients), '餐食份量或营养快照不正确。');
    for(const i of m.items)for(const key of ['sourceUrl','sourceDescription'])assert(i[key]===undefined || str(i[key],2000), '餐食来源信息格式不正确。');
    mealIds.add(m.id);
  }
  return data;
}
function empty() { return {version:1,revision:0,profile:{name:'',height:'',weight:'',goal:'均衡饮食',allergens:'',targets:{kcal:null,protein:null,fat:null,carbs:null}},foods:[],meals:[]}; }
class Repository {
  constructor(dir) { this.file = path.join(dir, 'keepfit.json'); this.queue = Promise.resolve(); }
  async load() { try { return validate(JSON.parse(await fs.readFile(this.file,'utf8'))); } catch(e) { if(e.code === 'ENOENT') return empty(); throw new Error('本地数据无法读取，原文件已保留。' + e.message); } }
  async atomicWrite(data) { await fs.mkdir(path.dirname(this.file),{recursive:true}); const temp = this.file + '.' + crypto.randomUUID() + '.tmp'; try { await fs.writeFile(temp, JSON.stringify(data), 'utf8'); await fs.rename(temp,this.file); } finally { await fs.rm(temp,{force:true}); } }
  save(data) { const task = this.queue.then(async () => { validate(data); const existing = await this.load(); assert(data.revision === existing.revision, '数据已经更新，请重新打开应用后再编辑。'); const result = {...data, revision: existing.revision+1}; await this.atomicWrite(result); return result; }); this.queue = task.catch(()=>{}); return task; }
  restore(data) { const task = this.queue.then(async () => { validate(data); let revision=0; try { revision=(await this.load()).revision; } catch { /* Recovery is explicit; preserve corrupt original before replacing. */ } await fs.mkdir(path.dirname(this.file),{recursive:true}); await fs.copyFile(this.file,this.file+'.before-restore').catch(e => {if(e.code!=='ENOENT') throw e;}); const result = {...data, revision:revision+1}; await this.atomicWrite(result); return result; }); this.queue = task.catch(()=>{}); return task; }
}
function encodeBackup(store) { const payload = JSON.stringify(validate(store)); return JSON.stringify({format:'keepfit-backup',version:1,sha256:crypto.createHash('sha256').update(payload).digest('hex'),payload}); }
function decodeBackup(raw) { const b = JSON.parse(raw); assert(b.format === 'keepfit-backup' && b.version === 1 && typeof b.payload === 'string', '不是受支持的 KeepFit 备份。'); assert(crypto.createHash('sha256').update(b.payload).digest('hex') === b.sha256, '备份校验失败，现有记录未更改。'); return validate(JSON.parse(b.payload)); }
module.exports = { Repository, validate, empty, encodeBackup, decodeBackup };
