
const $ = (sel)=>document.querySelector(sel);
const base = ()=>$('#baseUrl').value.replace(/\/$/,''); 

async function getJSON(path, opts={}){
  const r = await fetch(base()+path, opts);
  if(!r.ok) throw new Error(await r.text());
  return r.json();
}

function html(strings,...vals){ return strings.map((s,i)=>s+(vals[i]??'')).join(''); }

const routes = {
  '#/dashboard': async ()=>{
    const h = await getJSON('/health');
    $('#content').innerHTML = html`
      <div class="grid grid-cols-3 gap-3">
        <div class="p-3 bg-white shadow rounded">Health: <pre>${JSON.stringify(h,null,2)}</pre></div>
        <div class="p-3 bg-white shadow rounded"><a class="text-blue-700" href="${base()}/metrics" target="_blank">/metrics</a></div>
      </div>`;
  },
  '#/datasets': async ()=>{
    $('#content').innerHTML = html`
      <div class="bg-white p-3 shadow rounded">
        <h2 class="font-semibold mb-2">Upload predictions (contract)</h2>
        <textarea id="preds" class="border w-full h-40">{ "items":[{"image_id":"a.jpg","pred_count":10,"gt_count":10,"posterior":0.9,"label_ok":1,"pred_len_cm":80}],"gt_len_cm":{"a.jpg":80}}</textarea>
        <div class="mt-2"><button id="sendPreds" class="bg-blue-600 text-white px-2 py-1 rounded">Send</button></div>
      </div>`;
    $('#sendPreds').onclick=async()=>{
      const payload = JSON.parse($('#preds').value);
      const ds='web';
      await getJSON(`/datasets/${ds}/predictions`,{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(payload)});
      alert('Uploaded');
    };
  },
  '#/enroll': async ()=>{
    $('#content').innerHTML = html`
      <div class="bg-white p-3 shadow rounded">
        <input id="sku" placeholder="SKU" class="border p-1"/> <input id="family" value="yaourt_pot" class="border p-1"/>
        <button id="enrollBtn" class="bg-blue-600 text-white px-2 py-1 rounded">Enroll</button>
        <pre id="enrollOut"></pre>
      </div>`;
    $('#enrollBtn').onclick=async()=>{
      const fd = new FormData(); fd.append('family',$('#family').value);
      const r = await fetch(base()+`/sku/${$('#sku').value}/enroll`,{method:'POST',body:fd});
      $('#enrollOut').textContent = await r.text();
    };
  },
  '#/index': async ()=>{
    $('#content').innerHTML = html`
      <div class="bg-white p-3 shadow rounded">
        <input id="fam" value="yaourt_pot" class="border p-1"/> 
        <button id="rebuild" class="bg-blue-600 text-white px-2 py-1 rounded">Rebuild</button>
        <button id="stats" class="bg-slate-600 text-white px-2 py-1 rounded">Stats</button>
        <pre id="idxOut"></pre>
      </div>`;
    $('#rebuild').onclick=async()=>$('#idxOut').textContent = JSON.stringify(await getJSON(`/index/${$('#fam').value}/rebuild?dual=true`,{method:'POST'}),null,2);
    $('#stats').onclick=async()=>$('#idxOut').textContent = JSON.stringify(await getJSON(`/index/${$('#fam').value}/stats`),null,2);
  },
  '#/infer': async ()=>{
    $('#content').innerHTML = html`
      <div class="bg-white p-3 shadow rounded">
        <input type="file" id="img" accept="image/*"/>
        <input id="family2" value="yaourt_pot" class="border p-1"/>
        <label><input id="dbg" type="checkbox" checked/> debug_overlays</label>
        <button id="inferBtn" class="bg-blue-600 text-white px-2 py-1 rounded">Infer</button>
        <div id="res" class="mt-2"></div>
      </div>`;
    $('#inferBtn').onclick=async()=>{
      const fd = new FormData();
      fd.append('image',$('#img').files[0]);
      fd.append('family',$('#family2').value); fd.append('banner','web'); fd.append('debug_overlays',$('#dbg').checked);
      const r = await fetch(base()+"/shelf/infer/v2",{method:'POST',body:fd}); const j = await r.json();
      $('#res').innerHTML = '<pre>'+JSON.stringify(j.telemetry,null,2)+'</pre>' + 
        Object.entries(j.debug_overlays||{}).map(([k,v])=>`<div><h4>${k}</h4><img src="${v}" class="border"/></div>`).join('');
    };
  },
  '#/bench': async ()=>{
    $('#content').innerHTML = html`
      <div class="bg-white p-3 shadow rounded">
        <input id="ds" value="web" class="border p-1"/>
        <button id="runBench" class="bg-blue-600 text-white px-2 py-1 rounded">Run</button>
        <div id="bout"></div>
      </div>`;
    $('#runBench').onclick=async()=>{
      const j = await getJSON('/bench/run',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({dataset:$('#ds').value})});
      const job=j.job_id;
      const rep = await getJSON(`/bench/${job}/report.json`);
      $('#bout').innerHTML = '<pre>'+JSON.stringify(rep,null,2)+'</pre>';
    };
  },
  '#/calibrate': async ()=>{
    $('#content').innerHTML = html`
      <div class="bg-white p-3 shadow rounded">
        <input id="famc" value="yaourt_pot" class="border p-1"/>
        <button id="runCal" class="bg-blue-600 text-white px-2 py-1 rounded">Run calibration</button>
        <pre id="calout"></pre>
      </div>`;
    $('#runCal').onclick=async()=>{
      const job = await getJSON('/calibrate/run',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({family:$('#famc').value,mode:'isotonic',target_fpr:0.005})});
      const st = await getJSON(`/calibrate/${job.job_id}/status`);
      $('#calout').textContent = JSON.stringify(st,null,2);
    };
  },
  '#/admin': async ()=>{
    const cfg = await getJSON('/admin/config');
    $('#content').innerHTML = html`
      <div class="bg-white p-3 shadow rounded">
        <textarea id="cfg" class="border w-full h-80">${JSON.stringify(cfg,null,2)}</textarea>
        <div class="mt-2"><button id="putCfg" class="bg-blue-600 text-white px-2 py-1 rounded">PUT /admin/config</button></div>
      </div>`;
    $('#putCfg').onclick=async()=>{
      await getJSON('/admin/config',{method:'PUT',headers:{'content-type':'application/json'},body:$('#cfg').value});
      alert('Saved');
    };
  }
};

window.addEventListener('hashchange', ()=>{ (routes[location.hash]||routes['#/dashboard'])(); });
window.addEventListener('load', ()=>{
  document.getElementById('saveCfg').onclick=async()=>{
    const cfg = await getJSON('/admin/config');
    await getJSON('/admin/config',{method:'PUT',headers:{'content-type':'application/json'},body:JSON.stringify(cfg)});
    alert('Config saved');
  };
  (routes[location.hash]||routes['#/dashboard'])();
});
