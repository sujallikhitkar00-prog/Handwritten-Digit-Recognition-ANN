const canvas=document.getElementById('drawCanvas'),ctx=canvas.getContext('2d');
ctx.fillStyle='#fff';ctx.fillRect(0,0,canvas.width,canvas.height);
ctx.strokeStyle='#000';ctx.lineWidth=19;ctx.lineCap='round';ctx.lineJoin='round';
let drawing=false,hasInk=false;
function point(e){const r=canvas.getBoundingClientRect();return{x:(e.clientX-r.left)*canvas.width/r.width,y:(e.clientY-r.top)*canvas.height/r.height}}
canvas.addEventListener('pointerdown',e=>{drawing=true;hasInk=true;canvas.setPointerCapture(e.pointerId);const p=point(e);ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.lineTo(p.x+.1,p.y+.1);ctx.stroke()});
canvas.addEventListener('pointermove',e=>{if(!drawing)return;const p=point(e);ctx.lineTo(p.x,p.y);ctx.stroke()});
['pointerup','pointercancel','lostpointercapture'].forEach(n=>canvas.addEventListener(n,()=>drawing=false));
document.getElementById('clearBtn').onclick=()=>{ctx.fillStyle='#fff';ctx.fillRect(0,0,canvas.width,canvas.height);hasInk=false;document.getElementById('digitResult').textContent='?';document.getElementById('confidence').textContent='Draw a digit to begin';document.getElementById('probabilityBars').innerHTML='';};
document.getElementById('predictBtn').onclick=async()=>{
 if(!hasInk){document.getElementById('status').textContent='Please draw a digit first.';return;}
 const btn=document.getElementById('predictBtn');btn.disabled=true;btn.textContent='Predicting…';
 try{const res=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image:canvas.toDataURL('image/png')})});const data=await res.json();if(!res.ok)throw new Error(data.error||'Prediction failed');
 document.getElementById('digitResult').textContent=data.digit;document.getElementById('confidence').textContent=`Confidence: ${data.confidence}%`;
 document.getElementById('probabilityBars').innerHTML=data.probabilities.map((v,i)=>`<div class="bar-row"><b>${i}</b><div class="track"><div class="fill" style="width:${v}%"></div></div><span>${v.toFixed(1)}%</span></div>`).join('');
 document.getElementById('status').textContent='Prediction completed successfully.';
 }catch(err){document.getElementById('status').textContent=err.message;}finally{btn.disabled=false;btn.textContent='✦ Predict digit';}
};
document.getElementById('uploadInput').onchange=e=>{const f=e.target.files[0];if(!f)return;const img=new Image();img.onload=()=>{ctx.fillStyle='#fff';ctx.fillRect(0,0,280,280);const scale=Math.min(230/img.width,230/img.height);const w=img.width*scale,h=img.height*scale;ctx.drawImage(img,(280-w)/2,(280-h)/2,w,h);hasInk=true;URL.revokeObjectURL(img.src)};img.src=URL.createObjectURL(f)};
fetch('/health').then(r=>r.json()).then(d=>document.getElementById('status').textContent=d.model_ready?'Model status: ready':'Model not trained yet — run python train.py').catch(()=>document.getElementById('status').textContent='Backend connection unavailable.');
