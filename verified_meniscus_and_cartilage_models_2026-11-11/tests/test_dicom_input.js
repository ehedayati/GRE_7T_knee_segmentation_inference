// DICOM picker regression checks with a simulated browser. No image files are used.
const fs=require('fs'),path=require('path'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync(path.join(__dirname,'..','segmentation_ui.html'),'utf8');
assert(html.includes('<option value="dicom">GRE DICOM folder</option>'));
assert(html.includes('<details><summary>Processing log</summary>'));
const nodes={};
function node(id){
 if(nodes[id])return nodes[id];
 const element={value:'',textContent:'',children:[],dataset:{},disabled:false,
  checked:true,hidden:false,replaceChildren(){this.children=[];},append(child){this.children.push(child);},
  close(){this.open=false;},showModal(){this.open=true;},focus(){},setCustomValidity(){}};
 if(id==='device'){
  element.value='cpu';element.options=[{value:'auto'},{value:'cpu'}];
 }
 return nodes[id]=element;
}
const requests=[];
const context=vm.createContext({document:{getElementById:node,createElement:()=>({setAttribute(){}})},
 sessionStorage:{getItem:()=>'',setItem(){}},location:{search:'',pathname:'/'},history:{replaceState(){}},
 URLSearchParams,setTimeout(){},setInterval(){},fetch:(url,options)=>{
  requests.push({url,options});
  if(url.startsWith('/api/browse?')){
   const args=new URL(url,'http://localhost').searchParams;
   const folder=args.get('path'), parent=folder.slice(0,folder.lastIndexOf('/'))||'/';
   return Promise.resolve({ok:true,json:async()=>({path:folder,parent,entries:[]})});
  }
  return new Promise(()=>{});
 }});
vm.runInContext(html.split('<script>')[1].split('</script>')[0],context);

async function changeFormat(format){
 node('pickerInputType').value=format;
 await node('pickerInputType').onchange();
}
async function openPath(folder){
 node('browsePath').value=folder;
 node('browsePath').oninput();
 await node('browsePath').onkeydown({key:'Enter',preventDefault(){}});
}

(async()=>{
 vm.runInContext("startDir='/data';",context);
 node('input').value='/data/old.nii.gz';

 await node('browseInput').onclick();
 assert.equal(node('pickerFormat').hidden,false);
 assert.equal(node('pickerInputType').value,'nifti');
 await changeFormat('dicom');
 assert.equal(node('selectFolder').hidden,false);
 assert.equal(node('selectFolder').textContent,'Use this folder');
 assert(requests.some(r=>r.url.includes('mode=dicom')));
 node('closeBrowser').onclick();
 assert.equal(node('input').value,'/data/old.nii.gz');
 assert.equal(context.inputFormat(),'nifti');

 await node('browseInput').onclick();
 await changeFormat('dicom');
 await openPath('/data/study/GRE series');
 const crumb=node('breadcrumbs').children.find(entry=>entry.textContent==='data');
 await crumb.onclick();
 assert.equal(node('browsePath').value,'/data');
 await openPath('/data/study/GRE series');
 node('selectFolder').onclick();
 assert.equal(node('input').value,'/data/study/GRE series');
 assert.equal(context.inputFormat(),'dicom');
 assert.equal(node('outputParent').value,'/data/study');
 assert.equal(node('outputName').value,'GRE series_results');

 await node('browseOutput').onclick();
 assert.equal(node('pickerFormat').hidden,true);
 await openPath('/results');
 node('selectFolder').onclick();
 node('outputName').value='FU_03';

 await node('browseInput').onclick();
 assert.equal(node('browsePath').value,'/data/study/GRE series');
 await openPath('/data/another GRE');
 node('selectFolder').onclick();
 assert.equal(node('outputParent').value,'/results');
 node('radius').value='1';node('runForm').onsubmit({preventDefault(){}});
 const body=JSON.parse(requests.filter(r=>r.url==='/api/run').at(-1).options.body);
 assert.equal(body.input_type,'dicom');assert.equal(body.input,'/data/another GRE');
 assert.equal(body.output_name,'FU_03');
 assert.deepEqual(Array.from(context.progressNames({settings:{input_type:'dicom',all_echoes:true}})),
  ['DICOM conversion','Cartilage','Joint model','Meniscus correction','Merge','All echoes']);
 assert.deepEqual(Array.from(context.progressNames({settings:{input_type:'dicom',all_echoes:false}})),
  ['DICOM conversion','Cartilage','Joint model','Meniscus correction','Merge']);
 assert.equal(context.progressNames({settings:{input_type:'nifti',all_echoes:false}}).length,4);

 // Reload restores the original source folder and format.
 node('input').value='';vm.runInContext('restoreSettings=true;',context);
 context.render({state:'completed',stage:6,total:6,message:'Completed',logs:[],outputs:[],
  python:'/python',start_dir:'/data',settings:{input_type:'dicom',input:'/data/study/GRE series',
   output:'/results/FU_03',output_parent:'/results',output_name:'FU_03',device:'cpu',radius:1,all_echoes:true}});
 assert.equal(context.inputFormat(),'dicom');
 assert.equal(node('input').value,'/data/study/GRE series');
 assert.equal(node('steps').children[0].textContent,'1. DICOM conversion');

 node('input').value='/data/new.nii.gz';node('input').oninput();
 await node('browseInput').onclick();
 assert.equal(node('selectFolder').hidden,true);
 assert.equal(node('pickerInputType').value,'nifti');
 assert.equal(node('browsePath').value,'/data');
 console.log('PASS: MRI picker formats, cancellation, folder navigation, output paths, payload, progress and restored settings.');
})().catch(error=>{console.error(error);process.exitCode=1;});
