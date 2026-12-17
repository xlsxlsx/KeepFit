const {spawn}=require('node:child_process');
const path=require('node:path');
const {version}=require('../package.json');
const args=[require.resolve('electron-builder/cli.js'),'--win','--dir','--config.win.signAndEditExecutable=false','--config.electronDist=node_modules/electron/dist',`--config.directories.output=release/KeepFit-${version}`];
const child=spawn(process.execPath,args,{cwd:path.resolve(__dirname,'..'),stdio:'inherit',windowsHide:true});
child.on('error',e=>{console.error(e);process.exitCode=1;});
child.on('exit',code=>{process.exitCode=code??1;});
