import { describe,it,expect } from 'vitest';
import { createRequire } from 'node:module';
import { mkdtemp,readFile,writeFile,mkdir } from 'node:fs/promises';
import { join } from 'node:path';
const require=createRequire(import.meta.url);
const {Repository,empty,encodeBackup,decodeBackup,validate}=require('../desktop/store.cjs');
async function testDir(){const dir=join(process.cwd(),'test-results');await mkdir(dir,{recursive:true});return mkdtemp(join(dir,'store-'));}
describe('desktop data integrity',()=>{
  it('persists and rejects stale concurrent writes',async()=>{const dir=await testDir();const repo=new Repository(dir);const initial=await repo.load();const saved=await repo.save(initial);expect(saved.revision).toBe(1);await expect(repo.save(initial)).rejects.toThrow('数据已经更新');expect((await repo.load()).revision).toBe(1);});
  it('detects backup corruption before restoring',()=>{const backup=JSON.parse(encodeBackup(empty()));backup.payload=backup.payload.replace('均衡饮食','损坏内容');expect(()=>decodeBackup(JSON.stringify(backup))).toThrow('备份校验失败');});
  it('recovers corrupt local data only with explicit restore and preserves original',async()=>{const dir=await testDir();const repo=new Repository(dir);await writeFile(join(dir,'keepfit.json'),'corrupt');await expect(repo.load()).rejects.toThrow();await repo.restore(decodeBackup(encodeBackup(empty())));expect(await readFile(join(dir,'keepfit.json.before-restore'),'utf8')).toBe('corrupt');expect((await repo.load()).version).toBe(1);});
  it('rejects malformed nutrition and duplicate IDs',()=>{const data=empty();data.profile.targets.kcal=-1;expect(()=>validate(data)).toThrow();data.profile.targets.kcal=null;const f={id:'a',name:'a',state:'熟食',source:'test',version:'1',allergens:[],nutrients:{kcal:1,protein:null,fat:null,carbs:null}};data.foods=[f,f];expect(()=>validate(data)).toThrow();});
  it('roundtrips embedded photos and historical snapshots',()=>{const data=empty();data.meals=[{id:'m',date:'2026-11-04',slot:'早餐',note:'test',createdAt:'now',updatedAt:'now',image:'data:image/jpeg;base64,/9j/2Q==',items:[{foodId:'old',name:'历史食物',grams:100,source:'old source',foodVersion:'v1',nutrients:{kcal:123,protein:null,fat:0,carbs:5}}]}];expect(decodeBackup(encodeBackup(data))).toEqual(data);});
});
