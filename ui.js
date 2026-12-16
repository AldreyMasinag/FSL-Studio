'use strict';
const $=id=>document.getElementById(id),token=document.querySelector('meta[name=session]').content
let catalog,words,choice=7,stream,active=false,playing=null,latest=null,filter='All'
let epoch=0,recording=false,pending=null,issue=null,frameCount=0,ready=false
const canvas=document.createElement('canvas');canvas.width=640;canvas.height=360
const ctx=canvas.getContext('2d'),pen=$('marks').getContext('2d')
const pause=ms=>new Promise(resolve=>setTimeout(resolve,ms))
async function api(path,data={}){
 const res=await fetch('/'+path,{method:'POST',headers:{'X-Token':token,'X-Lighting':$('lightT').value},body:data instanceof Blob?data:JSON.stringify(data)})
 const o=await res.json()
 if(!res.ok)throw Error(o.error||'Cannot reach the app.')
 return o
}
function notice(text=''){$('notice').textContent=text;$('notice').hidden=!text}
function report(e){notice(e.message||String(e))}
function bind(id,action){$(id).onclick=()=>{notice();Promise.resolve().then(action).catch(report)}}
function tab(name){
 if(active)return
 if(name!=='Translate')translator.close()
 if(playing)playing.pause()
 notice()
 for(const b of document.querySelectorAll('[data-tab]')){
   $(b.dataset.tab).hidden=b.dataset.tab!==name;b.classList.toggle('chosen',b.dataset.tab===name)
 }
 if(name!=='Practice'){$('guide').pause();stopCamera()}
 else $('guide').play().catch(()=>{})
 window.scrollTo(0,0)
}
function busy(value){
 $('testing').disabled=$('nextTrial').disabled=value;active=value;$('lightP').disabled=value
 for(const id of ['demo','enable','off','record','word','source','next','prev','restore','train','undo','save'])$(id).disabled=value
 $('off').disabled=value||!stream;$('record').disabled=value||!stream||!ready;$('zoom').disabled=value
}
function select(id){
 if(choice!==+id){
  $('teach').hidden=$('again').hidden=true
  $('alternatives').replaceChildren()
  $('guess').textContent='Waiting for a sign'
  $('resultTag').textContent='Recognition'
  $('detail').textContent='Record your next attempt when ready.'
  $('savedmsg').textContent=''
  latest=null
 }
 choice=+id;const t=words[choice];$('word').value=id
 $('guide').src='/media/'+id+'.mp4';$('guide').playbackRate=1;$('slow').textContent='0.5× speed'
 updateTrials();$('fil').textContent=t.fil;$('english').textContent=t.label+' · '+t.category
}
function listen(id){
 if(playing)playing.pause()
 playing=new Audio('/media/'+id+'.mp3')
 playing.play().catch(()=>notice('Press Listen to play the Filipino audio.'))
}
function updateTrials(){
 const seen=new Set(catalog.trials.map(r=>+r.expected_id))
 const total=catalog.trials.length,good=catalog.trials.filter(r=>r.outcome==='Correct').length
 $('target').textContent=$('testing').checked?'Sign '+words[choice].fil+(total?' · '+good+'/'+total+' correct':' · Ready for your first test'):'Test a sign without training on it'
 $('tested').textContent=seen.size+' / '+catalog.words.length+' signs tested · '+total+' attempts'
 $('export').disabled=!total
 return seen
}
function showLibrary(){
 const seen=updateTrials()
 const q=$('search').value.toLowerCase().trim()
 const items=catalog.words.filter(t=>(!$('remaining').checked||!seen.has(t.id))&&(filter==='All'||t.category===filter)&&(t.label+' '+t.fil).toLowerCase().includes(q))
 $('count').textContent=items.length?items.length+(items.length===1?' sign':' signs')+' · Choose a word to watch and practice.':'No matching signs. Try another category or clear the search.'
 $('library').replaceChildren()
 for(let t of items){
   const el=document.createElement('button')
   for(let [type,value] of [['small',t.category],['b',t.fil],['span',t.label]]){let label=document.createElement(type);label.textContent=value;el.append(label)}
   const tries=catalog.trials.filter(r=>+r.expected_id===t.id)
   if(tries.length){let tag=document.createElement('small');tag.className='testcount';tag.textContent=tries.filter(r=>r.outcome==='Correct').length+'/'+tries.length+' correct';el.append(tag)}
   el.onclick=()=>{select(t.id);tab('Practice')};$('library').append(el)
 }
}
function status(r){
 $('conditions').textContent=Object.entries(r.conditions).map(([k,n])=>($('condition').querySelector('[value='+k+']')?.textContent||'Untagged')+' · '+n).join('   /   ')
 $('totals').textContent=r.saved+' saved · '+r.used+' in use'+(r.variations?' · '+r.variations+' variations':'')
 $('counts').replaceChildren()
 for(const t of catalog.words)if(r.counts[t.id]){
  let line=document.createElement('div');line.className='row';line.textContent=t.fil
  let count=document.createElement('b');count.textContent=r.counts[t.id];line.append(count);$('counts').append(line)
 }
}
for(const id of ['lightT','lightP'])$(id).onchange=()=>{
 $('lightT').value=$('lightP').value=$(id).value
}
function lightText(r){return (r.dim?'Dim':'Lit')+(r.enhanced?' + boost':'')}
function tuneCamera(input){
 const track=input.getVideoTracks()[0]
 const caps=track.getCapabilities?.()||{}
 const advanced=[]
 for(let key of ['exposureMode','whiteBalanceMode']){
  if(caps[key]?.includes('continuous'))advanced.push({[key]:'continuous'})
 }
 if(advanced.length)track.applyConstraints({advanced}).catch(()=>{})
 let busy=false,last=0,short=false,streak=0
 return r=>{
  // Prefer a shorter exposure only on a well-lit, stable signal. Return
  // to camera auto-exposure if light drops. Avoid any unsupported modes.
  if(!caps.exposureMode?.includes('manual')||!caps.exposureMode.includes('continuous')||
     !caps.exposureTime||busy||track.readyState!=='live')return
  streak=r.level>175&&!r.enhanced?streak+1:0
  const fast=short?r.level>130&&!r.enhanced:streak>=15
  if(fast===short||performance.now()-last<2000)return
  let settings={exposureMode:'continuous'}
  if(fast){
   const current=track.getSettings().exposureTime
   const {min,step}=caps.exposureTime
   if(!current||!step||current<=min+step)return
   settings={exposureMode:'manual',exposureTime:min+Math.floor((current-min)*.70/step)*step}
  }
  last=performance.now();busy=true
  track.applyConstraints({advanced:[settings]}).then(()=>{
    short=track.getSettings().exposureMode==='manual'
  }).catch(()=>{}).finally(()=>{busy=false})
 }
}
async function camera(){
 stopCamera()
 const attempt=epoch
 if(!navigator.mediaDevices)throw Error('Open the local app in Chrome or Edge to use your webcam.')
 const deviceId=$('source').value
 try{
 const input=await navigator.mediaDevices.getUserMedia({audio:false,video:{deviceId:deviceId?{exact:deviceId}:undefined,frameRate:{ideal:30},width:{ideal:1280},height:{ideal:720}}})
 if(attempt!==epoch){input.getTracks().forEach(t=>t.stop());return}
 stream=input
 $('webcam').srcObject=stream;await $('webcam').play()
 $('source').replaceChildren()
 let list=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==='videoinput')
 list.forEach((d,i)=>$('source').add(new Option(d.label||'Camera '+(i+1),d.deviceId)))
 const selected=stream.getVideoTracks()[0].getSettings().deviceId
 if(selected)$('source').value=selected
 if(!$('source').value)$('source').replaceChildren(new Option('Active camera',''))
 $('welcome').hidden=true;$('cameraLabel').textContent='Camera on · mirrored'
 $('frames').textContent='3 seconds';busy(false)
 const w=$('webcam').videoWidth;canvas.width=w>=1280?1280:w>=960?960:640;canvas.height=canvas.width*9/16
 $('tracking').hidden=$('tools').hidden=false;$('handCount').textContent='Starting…';$('handCount').classList.remove('ok')
 $('hint').textContent='Preparing tracker';$('rate').textContent=''
 issue=null;startPreview(epoch,tuneCamera(input))
 }catch(e){stopCamera();throw Error('Camera unavailable. Allow camera access, close other camera apps or try another input. You can still test a sample.')}
}
function stopCamera(){
 epoch++;ready=false;recording=false
 $('tracking').hidden=$('tools').hidden=$('teach').hidden=true
 if(stream)api('stop').catch(()=>{})
 if(stream)stream.getTracks().forEach(t=>t.stop())
 stream=null;$('webcam').srcObject=null;$('welcome').hidden=false;$('cameraLabel').textContent='Your camera'
 pen.clearRect(0,0,640,360);$('record').disabled=$('off').disabled=true
}
function snapshot(){
 let v=$('webcam'),w=v.videoWidth,h=v.videoHeight,cw=Math.min(w,h*16/9),ch=cw*9/16
 if(!w||!h||!stream?.active)throw Error('Camera stopped. Restart the camera and try again.')
 cw/=+$('zoom').value;ch/=+$('zoom').value
 $('webcam').style.transform='scaleX(-1) scale('+$('zoom').value+')'
 ctx.drawImage(v,(w-cw)/2,(h-ch)/2,cw,ch,0,0,canvas.width,canvas.height)
 return new Promise(resolve=>canvas.toBlob(resolve,'image/jpeg',.90))
}
async function startPreview(id,tune){
 let start=performance.now(),count=0
 while(stream&&id===epoch){
  let before=performance.now()
  try{
   let data=await snapshot()
   if(id!==epoch||!stream)return
   let save=recording
   pending=api(save?'frame':'preview',data)
   let r=await pending
   if(id!==epoch)return
   if(save)frameCount++
   if(!ready){ready=true;busy(active)}
   tune(r);draw(r.points)
   $('handCount').textContent=r.hands===0?'No hands':r.hands===1?'1 hand':'2 hands'
   $('handCount').classList.toggle('ok',!!r.hands)
   $('hint').textContent=lightText(r)+' · '+r.hint
   count++
   let now=performance.now()
   if(now-start>900){$('rate').textContent=Math.round(1000*count/(now-start))+' fps · '+canvas.height+'p';start=now;count=0}
  }catch(e){
    if(id!==epoch)return
    issue=e;stopCamera();report(e);return
  }
  await pause(Math.max(0,50-(performance.now()-before)))
 }
}
function draw(points,brush=pen,show=$('dots').checked){
 renderPoints(points,brush,show)
}
function renderPoints(points,pen,show){
 pen.clearRect(0,0,640,360);if(!show)return;pen.lineWidth=2;pen.strokeStyle='#92ffb6';pen.fillStyle='#fff'
 for(let hand of points){
  if(!hand[0][0]&&!hand[0][1])continue
  for(let chain of [[0,1,2,3,4],[0,5,6,7,8],[5,9,10,11,12],[9,13,14,15,16],[13,17,18,19,20],[17,0]]){
   pen.beginPath();for(let j of chain)pen.lineTo(hand[j][0]*640,hand[j][1]*360);pen.stroke()
  }
  hand.forEach(([x,y],j)=>{pen.beginPath();pen.fillStyle=j&&j%4===0?'#ffc656':'#fff';pen.arc(x*640,y*360,j&&j%4===0?3.6:2,0,Math.PI*2);pen.fill()})
 }
}
function result(r,example){
 latest=r;$('resultTag').textContent=example?'Test sample · '+words[choice].fil:'Webcam result · '+r.visible+' / '+r.n+' frames with hands'
 const id=r.choices[0]?.id
 $('guess').textContent=r.accepted?words[id].fil:'Try again'
 $('detail').textContent=r.accepted?words[id].label+' · Check the word before using it.':r.reason
 $('again').hidden=!r.accepted;$('again').onclick=()=>listen(id)
 $('alternatives').replaceChildren()
 $('teach').hidden=example||!!r.trial||!r.choices.length;$('truth').value=choice;$('savedmsg').textContent=''
 if(r.trial){
   catalog.trials.push(r.trial);showLibrary()
   $('resultTag').textContent=r.trial.outcome+' · Expected '+r.trial.expected
   $('savedmsg').textContent='Test logged · '+r.visible+' of '+r.n+' frames with hands'
 }
 if(!example&&!r.trial&&r.choices.length){
   for(const c of r.choices){const b=document.createElement('button');b.textContent=words[c.id].fil;b.title='Set this as the training label';b.onclick=()=>{$('truth').value=c.id};$('alternatives').append(b)}
 }
 if(r.accepted&&$('speak').checked)listen(id)
}
async function record(){
 if(!stream||active||!ready)return
 busy(true);$('guide').pause();$('teach').hidden=true;$('prompt').hidden=false
 $('prompt').textContent='Preparing tracker…';$('savedmsg').textContent=''
 try{
  await api('start')
  for(let i of [2,1]){$('prompt').textContent='Get ready · '+i;await pause(850)}
  if(issue)throw issue
  const start=performance.now();frameCount=0;recording=true
  while(performance.now()-start<3000){
    if(issue)throw issue
    let elapsed=performance.now()-start
    $('prompt').textContent=($('testing').checked?words[choice].fil:'Sign now')+' · '+((3000-elapsed)/1000).toFixed(1)+' s'
    $('progress').style.width=(elapsed/30)+'%';await pause(45)
  }
  recording=false
  if(pending)await pending
  if(issue)throw issue
  $('prompt').textContent='Checking…'
  let r=await api('finish',$('testing').checked?{test:true,target:choice}:{});result(r,false);$('guess').scrollIntoView({block:'nearest',behavior:'smooth'})
  $('frames').textContent=r.n+' frames'
 }catch(e){await api('cancel').catch(()=>{});throw e}
 finally{recording=false;$('prompt').hidden=true;$('progress').style.width='0';pen.clearRect(0,0,640,360);busy(false);$('guide').play().catch(()=>{})}
}
async function refreshResearch(){
 try{
  let {progress:p,report:r}=await api('research')
  $('labstatus').textContent=p.stage||'No experiment yet'
  $('labtime').textContent=Math.floor((p.seconds||0)/60)+'m '+((p.seconds||0)%60)+'s'
  $('labbar').value=p.percent||0
  let history=p.history||[],last=history.at(-1)
  $('labdetail').textContent=last&&p.percent<100?last.model+' · Best epoch '+p.best+' · '+last.correct+' correct on validation including simulated gaps':'Training uses separate source clips for fitting and validation.'
  if(!r.results)return
  const g=r.results.GRU
  $('stats').textContent=catalog.correct+' / '+catalog.test+' correct'
  $('report').textContent=catalog.wrong+' wrong · '+catalog.declined+' unclear on the original test recordings. Personal examples are excluded.'
  $('compare').textContent='105 supported signs. Test mode records your own results separately.'
  $('labdetail').textContent='GRU · '+catalog.words.length+' signs · '+r.counts.train+' original training clips · Best epoch '+g.epoch
  $('labnote').textContent='Source tests for each sign. Your own tests appear in Sign library.'
  if(!$('labgrid').children.length){
   let table=document.createElement('table')
   for(let line of [['Sign','Correct','Wrong','Unclear','Total'],...catalog.perSign.map(v=>[words[v.id].fil,v.correct,v.wrong.length,v.declined,v.total])]){
    let row=table.insertRow();for(let t of line){let cell=row.insertCell();cell.textContent=t}
   }
   $('labgrid').replaceChildren(table)
  }
 }catch(e){$('labstatus').textContent='Training results unavailable'}
}
async function init(){
 catalog=await api('status');words=Object.fromEntries(catalog.words.map(w=>[w.id,w]))
 for(const b of document.querySelectorAll('[data-tab]'))b.onclick=()=>tab(b.dataset.tab)
 $('source').replaceChildren(new Option('Default camera',''))
 try{let all=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==='videoinput'&&d.deviceId)
 all.forEach((d,i)=>$('source').add(new Option(d.label||'Camera '+(i+1),d.deviceId)))}catch{}
 for(let t of catalog.words)for(const id of ['word','truth'])$(id).add(new Option(t.fil+' / '+t.label,t.id))
 $('word').onchange=e=>select(e.target.value)
 $('zoom').oninput=()=>{$('zoomLabel').textContent=(+$('zoom').value).toFixed(1)+'×'}
 $('source').onchange=()=>camera().catch(report)
 for(let [id,d] of [['prev',-1],['next',1]])bind(id,()=>{let a=catalog.words;select(a[(a.findIndex(t=>t.id===choice)+d+a.length)%a.length].id)})
 bind('slow',()=>{let v=$('guide');v.playbackRate=v.playbackRate===1?.5:1;$('slow').textContent=v.playbackRate===1?'0.5× speed':'Normal speed'})
 bind('listen',()=>listen(choice));bind('browse',()=>tab('Signs'));bind('enable',camera);bind('off',stopCamera);bind('record',record)
 bind('demo',async()=>{busy(true);try{result(await api('replay',{id:choice}),true)}finally{busy(false)}})
 bind('save',async()=>{
   const id=+$('truth').value;busy(true);$('savedmsg').textContent=$('augment').checked?'Checking four camera views…':'Saving…'
   try{let saved=await api('save',{id,key:latest.key,condition:$('condition').value,augment:$('augment').checked});status(saved);$('teach').hidden=true;$('savedmsg').textContent='Saved as '+words[id].fil+' · '+saved.added.length+' extra camera views. Retrain in My model to use it.'}
   catch(e){$('savedmsg').textContent='Save failed. Please retry.';throw e}
   finally{busy(false)}
 })
 for(let [button,op,msg] of [['train','train','Updated the classifier with all saved examples.'],['restore','base','Using the original model. Your examples are still saved.'],['undo','undo','Removed the most recent active example.']]){
  bind(button,async()=>{if(active)return
   if(op==='undo'&&!confirm('Remove the last saved example?'))return
   busy(true);$('update').textContent='Working…'
   try{let r=await api(op);status(r);$('update').textContent=r.saved===0&&op==='train'?'Save a webcam example first.':msg}
   finally{busy(false)}
  })
 }
 $('remaining').onchange=showLibrary
 $('testing').onchange=()=>{
   $('teach').hidden=true;$('testnote').hidden=!$('testing').checked
   updateTrials()
 }
 bind('nextTrial',()=>{
   let seen=updateTrials(),pool=catalog.words.filter(w=>!seen.has(w.id))
   if(!pool.length)return notice('All signs tested. Select any sign to repeat it.')
   $('testing').checked=true;$('testing').onchange()
   select((pool.find(w=>w.id>choice)||pool[0]).id)
 })
 bind('export',async()=>{
   const r=await api('export')
   const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\uFEFF'+r.text],{type:'text/csv;charset=utf-8'}))
   a.download='FSL-Studio-tests.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)
 })
 $('search').oninput=showLibrary
 for(let label of ['All',...new Set(catalog.words.map(t=>t.category))]){
   let b=document.createElement('button');b.textContent=label;if(label==='All')b.className='chosen'
   b.onclick=()=>{filter=label;for(const f of $('filters').children)f.classList.toggle('chosen',f===b);showLibrary()};$('filters').append(b)
 }
 select(choice);showLibrary();status(catalog);busy(false);tab('Translate')
 refreshResearch()
 setInterval(()=>{if(!$('Model').hidden)refreshResearch()},3000)
 window.addEventListener('keydown',e=>{if(e.code==='Space'&&!active&&!e.repeat&&!$('Practice').hidden&&!['INPUT','SELECT','VIDEO'].includes(e.target.tagName)&&stream){e.preventDefault();record().catch(report)}})
 window.addEventListener('pagehide',stopCamera)
 setInterval(()=>api('ping').catch(()=>notice('Connection lost. Reopen FSL Studio using the launcher.')),30000)
}

