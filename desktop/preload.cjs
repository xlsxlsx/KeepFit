const {contextBridge,ipcRenderer}=require('electron');
contextBridge.exposeInMainWorld('keepfit',{
  load:()=>ipcRenderer.invoke('keepfit:load'),
  save:data=>ipcRenderer.invoke('keepfit:save',data),
  exportBackup:()=>ipcRenderer.invoke('keepfit:export-backup'),
  importBackup:()=>ipcRenderer.invoke('keepfit:import-backup'),
  modelStatus:()=>ipcRenderer.invoke('keepfit:model-status'),
  recognize:image=>ipcRenderer.invoke('keepfit:recognize',image),
  openModelFolder:()=>ipcRenderer.invoke('keepfit:open-model-folder'),
  openFoodSource:id=>ipcRenderer.invoke('keepfit:open-food-source',id)
});
