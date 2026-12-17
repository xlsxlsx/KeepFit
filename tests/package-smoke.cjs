const { _electron: electron, expect }=require('@playwright/test');
const path=require('node:path');
const fs=require('node:fs/promises');
(async()=>{
  const env={...process.env};delete env.ELECTRON_RUN_AS_NODE;
  const root=path.resolve(__dirname,'..');await fs.mkdir(path.join(root,'test-results'),{recursive:true});env.KEEPFIT_DATA_DIR=await fs.mkdtemp(path.join(root,'test-results','package-'));
  const app=await electron.launch({executablePath:process.env.KEEPFIT_TEST_PACKAGE||path.resolve(__dirname,`../release/KeepFit-${require('../package.json').version}/win-unpacked/KeepFit.exe`),env});
  try{
    const page=await app.firstWindow();
    await expect(page.getByRole('heading',{name:'把每一餐，变成对自己的照顾。'})).toBeVisible();
    if(await page.evaluate(()=>typeof window.require)!=='undefined')throw new Error('Renderer has Node access');
    if(!(await page.evaluate(()=>!!window.keepfit)))throw new Error('Desktop bridge unavailable');
    await page.getByRole('button',{name:'本地模型',exact:true}).click();
    await expect(page.getByRole('heading',{name:'数据与备份'})).toBeVisible();
    console.log('Packaged Windows executable opened successfully; desktop bridge available; no renderer Node access. No user records changed.');
  }finally{await app.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
