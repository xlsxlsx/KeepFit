const {_electron:electron,expect}=require('@playwright/test');
const fs=require('node:fs/promises');
const path=require('node:path');
(async()=>{
  const root=path.resolve(__dirname,'..');
  const data=await fs.mkdtemp(path.join(root,'test-results','model-'));
  const models=path.join(root,'models','cafsd-common20-v1');
  await fs.mkdir(path.join(data,'models'));
  for(const name of ['model.onnx','manifest.json'])await fs.copyFile(path.join(models,name),path.join(data,'models',name));
  await fs.writeFile(path.join(data,'runtime.json'),JSON.stringify({pythonPath:path.join(root,'.venv','Scripts','python.exe')}));
  const env={...process.env,KEEPFIT_DATA_DIR:data};delete env.ELECTRON_RUN_AS_NODE;
  const app=await electron.launch({executablePath:process.env.KEEPFIT_TEST_PACKAGE||path.join(root,'release',`KeepFit-${require('../package.json').version}`,'win-unpacked','KeepFit.exe'),env});
  try{
    const page=await app.firstWindow();
    await page.getByRole('button',{name:'记录一餐',exact:true}).click();
    const dialog=page.getByRole('dialog');
    const dataset=path.join(root,'data','prepared','cafsd-common20-v1');
    const lines=(await fs.readFile(path.join(dataset,'samples.csv'),'utf8')).split(/\r?\n/).slice(1).filter(Boolean);
    const sample=lines.find(x=>x.split(',')[2]==='test').split(',')[0];
    await dialog.getByLabel('选择餐食照片').setInputFiles(path.join(dataset,sample));
    await expect(dialog.getByAltText('待记录的餐食')).toBeVisible();
    await dialog.getByRole('button',{name:'本地识别',exact:true}).click();
    await expect(dialog.locator('.candidate-box')).toBeVisible({timeout:45000});
    await expect(dialog.locator('.candidate-box .tag')).toHaveCount(3);
    await expect(dialog.locator('.candidate-box')).toContainText('不会自动入账');
    await expect(page.locator('.energy-ring strong')).toHaveText('—');
    const candidates=await dialog.locator('.candidate-box .tag').allTextContents();
    await expect(dialog.locator('.reference-choice')).not.toHaveCount(0);
    await expect(dialog.locator('.reference-choice').first()).toContainText('官方参考');
    await dialog.locator('.candidate-box .tag').first().click();
    await expect(dialog.locator('.reference-choice')).not.toHaveCount(0);
    await expect(dialog.locator('.reference-choice').first()).toContainText('官方参考');
    await dialog.locator('.reference-choice').first().locator('button').first().click();
    await expect(dialog.locator('.selected-food')).toHaveCount(1);
    await expect(page.locator('.energy-ring strong')).toHaveText('—');
    await page.screenshot({path:path.join(root,'test-results','local-model-inference.png')});
    console.log(JSON.stringify({status:'passed',candidates,automaticMealCreated:false}));
  }finally{await app.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
