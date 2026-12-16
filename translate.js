'use strict';
const translator=(()=>{
 const v=$('tv'),brush=$('overlay').getContext('2d'),audio=new Audio()
 const frame=document.createElement('canvas'),c=frame.getContext('2d')
 frame.width=960;frame.height=540
 let gen=0,state=null,zoom=1,show=true,busyCmd=false,spoken=0,retry=false,serial=Promise.resolve(),rev=0
 const send=(path,data)=>{let q=serial.then(()=>api(path,data));serial=q.catch(()=>{});return q}
 function close(){
  gen++;rev++;busyCmd=false;retry=false;audio.pause();audio.onended=null
  if(v.srcObject){v.srcObject.getTracks().forEach(t=>t.stop());v.srcObject=null;send('stop').catch(()=>{})}
  state=null;brush.clearRect(0,0,640,360)
  $('idle').hidden=false;$('camtools').hidden=$('livebar').hidden=true
  $('power').disabled=false;$('power').textContent='Turn on camera'
  update()
 }
 function update(){
  let s=state,active=s?.phase==='active',speaking=s?.phase==='playback',n=s?.words.length||0
  let last=n?words[s.words[n-1]].fil:''
  let phase=!s?'Camera off':active?'Signing':speaking?'Speaking':'Standby'
  if(s?.segment)phase='Reading sign'
  if(s?.holding)phase='Hold to '+s.holding
  if(n)phase+='  ·  '+n+(n===1?' word':' words')
  const text={ready:'Raise both palms or tap Start',started:'Sign one word at a time',lower:'Lower your hands to begin',empty:'No words to play',cleared:'Words cleared',incomplete:'Keep your hands in view longer',invalid:'Unclear sign. Try again',word:last,duplicate:last+' · Repeat skipped',playing:retry?'Tap Play audio to continue':last,done:'Playback complete'}
  $('phase').textContent=phase
  $('latest').textContent=s?text[s.message]:'Translation'
  $('action').disabled=!s||busyCmd||(speaking&&!retry)
  $('action').classList.toggle('stop',active)
  $('action').textContent=active?'Stop & speak':speaking?(retry?'Play audio':'Playing…'):'Start'
  $('wipe').disabled=!s||busyCmd||(!active&&!speaking)
  $('holdbar').style.width=(100*(s?.progress||0))+'%'
 }
 function speak(){
  let id=gen,version=rev
  retry=false;update()
  audio.onended=()=>{
   if(id!==gen||version!==rev)return
   if(++spoken<state.words.length)speak()
   else command('done')
  }
  audio.src='/media/'+state.words[spoken]+'.mp3'
  audio.play().catch(()=>{if(id===gen&&version===rev){retry=true;update()}})
 }
 function accept(s){
  let begin=s.phase==='playback'&&state?.phase!=='playback'
  state=s;update()
  if(begin){spoken=0;speak()}
 }
 async function command(action){
  if(busyCmd)return
  const id=gen
  busyCmd=true;rev++;retry=false;audio.pause();update()
  try{let s=await send('command',{action});if(id===gen)accept(s)}
  catch(e){if(id===gen)report(e)}
  finally{if(id===gen){busyCmd=false;update()}}
 }
 async function open(deviceId){
  close();notice()
  const id=gen
  $('power').disabled=true;$('power').textContent='Connecting…'
  try{
   let input=await navigator.mediaDevices.getUserMedia({audio:false,video:{deviceId:deviceId?{exact:deviceId}:undefined,frameRate:{ideal:30},width:{ideal:1280},height:{ideal:720}}})
   if(id!==gen){input.getTracks().forEach(t=>t.stop());return}
   v.srcObject=input;await v.play()
   const devices=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==='videoinput')
   if(id!==gen)return
   $('device').replaceChildren(...devices.map((d,i)=>new Option(d.label||'Camera '+(i+1),d.deviceId)))
   $('device').hidden=devices.length<2
   $('device').value=input.getVideoTracks()[0].getSettings().deviceId||''
   let s=await send('command',{action:'reset'})
   if(id!==gen)return
   $('idle').hidden=true;$('camtools').hidden=$('livebar').hidden=false;$('signal').textContent='Finding hands…'
   accept(s)
   const tune=tuneCamera(input)
   let tick=performance.now(),frames=0,fps=''
   while(id===gen){
    let start=performance.now()
    if(!input.active)throw Error('Camera stopped.')
    if(!busyCmd&&state.phase!=='playback'){
     let w=v.videoWidth,h=v.videoHeight,cw=Math.min(w,h*16/9)/zoom,ch=cw*9/16,version=rev
     c.drawImage(v,(w-cw)/2,(h-ch)/2,cw,ch,0,0,960,540)
     let blob=await new Promise(resolve=>frame.toBlob(resolve,'image/jpeg',.9))
     if(id!==gen)return
     if(version!==rev)continue
     let r=await send('translate',blob)
     if(id!==gen)return
     if(version!==rev)continue
     draw(r.points,brush,show)
     tune(r)
     frames++
     const now=performance.now()
     if(now-tick>850){fps=' · '+Math.round(frames*1000/(now-tick))+' fps';tick=now;frames=0}
     const hint=r.hands?r.hands+(r.hands===1?' hand':' hands'):(r.dim?'Add front light':'No hands')
     $('signal').textContent=hint+' · '+lightText(r)+fps
     $('signal').title=r.hint
     accept(r.session)
    }else if(state.phase==='playback'){brush.clearRect(0,0,640,360);$('signal').textContent='Audio playback'}
    await pause(Math.max(1,50-performance.now()+start))
   }
  }catch(e){if(gen===id){close();notice(e.name==='NotAllowedError'?'Allow camera access in your browser, then try again.':e.message||'Check the camera connection.')}}
 }
 bind('power',()=>open());bind('cut',close);bind('wipe',()=>command('clear'))
 bind('action',()=>retry?speak():command(state.phase==='active'?'stop':'start'))
 $('device').onchange=e=>open(e.target.value)
 bind('magnify',()=>{zoom=zoom===1?1.3:zoom===1.3?1.6:1;v.style.transform='scaleX(-1) scale('+zoom+')';$('magnify').textContent=zoom+'×'})
 bind('lines',()=>{show=!show;$('lines').setAttribute('aria-pressed',show);$('lines').textContent=show?'Points on':'Points off'})
 bind('expand',()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen())
 window.addEventListener('pagehide',close)
 return {close}
})()
init().catch(report)
