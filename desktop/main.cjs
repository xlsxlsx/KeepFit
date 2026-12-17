const {app, BrowserWindow, ipcMain, dialog, shell} = require('electron');
const fs = require('node:fs/promises');
const path = require('node:path');
const os = require('node:os');
const {execFile} = require('node:child_process');
const {promisify} = require('node:util');
const {Repository, encodeBackup, decodeBackup} = require('./store.cjs');
const run = promisify(execFile);
let win, repo;
if (process.env.KEEPFIT_DATA_DIR) app.setPath('userData',path.resolve(process.env.KEEPFIT_DATA_DIR));
const modelDir = () => path.join(app.getPath('userData'),'models');
async function status() { try { const manifest = JSON.parse(await fs.readFile(path.join(modelDir(),'manifest.json'),'utf8')); if (!Array.isArray(manifest.labels) || manifest.labels.length < 2 || !manifest.labels.every(x => typeof x === 'string') || typeof manifest.version !== 'string') throw new Error('模型说明格式不正确'); await fs.access(path.join(modelDir(),'model.onnx')); return {ready:true,detail:`已安装 ${manifest.labels.length} 类食物模型。首轮基于单食物裁剪图训练，建议导入单个食物的近照；候选与份量均需确认。`,version:manifest.version}; } catch { return {ready:false,detail:'尚未安装微调模型，可继续手动记录。'}; } }
async function pythonExecutable() {
  if(process.env.KEEPFIT_PYTHON)return process.env.KEEPFIT_PYTHON;
  try { const config=JSON.parse(await fs.readFile(path.join(app.getPath('userData'),'runtime.json'),'utf8')); if(typeof config.pythonPath==='string'&&path.isAbsolute(config.pythonPath)){await fs.access(config.pythonPath);return config.pythonPath;} } catch {}
  const local=path.join(__dirname,'..','.venv','Scripts','python.exe');
  if(!app.isPackaged){try{await fs.access(local);return local;}catch{}}
  return 'python';
}
async function recognize(image) {
  if (!(await status()).ready) throw new Error('模型尚未安装，请先完成训练并放入模型目录。');
  if (typeof image !== 'string' || image.length > 3_000_000 || !/^data:image\/(jpeg|png|webp);base64,[A-Za-z0-9+/=]+$/.test(image)) throw new Error('照片格式不正确。');
  const temp = await fs.mkdtemp(path.join(os.tmpdir(),'keepfit-'));
  try { const file = path.join(temp,'image'); await fs.writeFile(file,Buffer.from(image.split(',')[1],'base64')); const script = app.isPackaged ? path.join(process.resourcesPath,'ml','infer.py') : path.join(__dirname,'..','ml','infer.py'); const {stdout} = await run(await pythonExecutable(),[script,'--model-dir',modelDir(),'--image',file],{timeout:45000,maxBuffer:1024*1024,windowsHide:true}); return JSON.parse(stdout); } catch(e) { throw new Error('本地识别未完成。请检查模型及 Python / onnxruntime / Pillow 安装。' + (e.stderr || e.message).slice(0,500)); } finally { await fs.rm(temp,{recursive:true,force:true}); }
}
if (!app.requestSingleInstanceLock()) app.quit();
else {
app.on('second-instance',()=>{if(win){if(win.isMinimized())win.restore();win.focus();}});
app.whenReady().then(async()=>{
  repo = new Repository(app.getPath('userData'));
  const handlers = {
    load: () => repo.load(), save: (_,data) => repo.save(data),
    'export-backup': async()=>{ const {filePath,canceled}=await dialog.showSaveDialog(win,{defaultPath:'KeepFit-backup.json',filters:[{name:'KeepFit 备份',extensions:['json']}]}); if(canceled||!filePath)return false; await fs.writeFile(filePath,encodeBackup(await repo.load()),'utf8'); return true; },
    'import-backup': async()=>{ const {filePaths,canceled}=await dialog.showOpenDialog(win,{properties:['openFile'],filters:[{name:'KeepFit 备份',extensions:['json']}]}); if(canceled)return null; if((await fs.stat(filePaths[0])).size>200_000_000)throw new Error('备份超过 200 MB，请分批整理数据。'); const data=decodeBackup(await fs.readFile(filePaths[0],'utf8')); const answer=await dialog.showMessageBox(win,{type:'question',buttons:['取消','恢复备份'],defaultId:0,cancelId:0,message:'用备份替换当前记录？',detail:'恢复前会自动保留当前数据副本。取消将保持现有记录。'}); if(answer.response!==1)return null; return repo.restore(data); },
    'model-status': status, recognize:(_,image)=>recognize(image),
    'open-model-folder': async()=>{await fs.mkdir(modelDir(),{recursive:true}); const error=await shell.openPath(modelDir()); if(error)throw new Error(error);},
    'open-food-source': async(_,id)=>{if(!Number.isSafeInteger(id)||id<1||id>1_000_000_000)throw new Error('食物来源编号无效。');await shell.openExternal(`https://fdc.nal.usda.gov/food-details/${id}/nutrients`);}
  };
  for(const [name,handler] of Object.entries(handlers)) ipcMain.handle('keepfit:'+name,(event,...args)=>{ if(!win || event.sender !== win.webContents || event.senderFrame !== win.webContents.mainFrame)throw new Error('不受支持的请求来源。'); return handler(event,...args); });
  win = new BrowserWindow({width:1400,height:940,minWidth:1000,minHeight:720,backgroundColor:'#f6f7f2',autoHideMenuBar:true,title:'KeepFit',webPreferences:{preload:path.join(__dirname,'preload.cjs'),contextIsolation:true,nodeIntegration:false,sandbox:true}});
  win.webContents.setWindowOpenHandler(()=>({action:'deny'}));
  win.webContents.on('will-navigate',e=>e.preventDefault());
  win.loadFile(path.join(__dirname,'..','dist','index.html'));
});
app.on('window-all-closed',()=>app.quit());
}
