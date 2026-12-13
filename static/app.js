
const $ = id => document.getElementById(id);
let orders = [], lastResult = null;
const toast = msg => { const el=$('toast'); if(!el)return; el.textContent=msg; el.classList.add('show'); setTimeout(()=>el.classList.remove('show'),2500); };
async function api(url, options={}) {
  const res=await fetch(url,{headers:{'Content-Type':'application/json'},...options});
  const data=await res.json();
  if(!res.ok) throw new Error(data.error || 'Request failed');
  return data;
}
function showPage(name){
  document.querySelectorAll('.page').forEach(p=>p.classList.toggle('active',p.id===name));
  document.querySelectorAll('.nav-link').forEach(b=>b.classList.toggle('active',b.dataset.page===name));
  $('mainNav')?.classList.remove('open');
  window.scrollTo({top:0,behavior:'smooth'});
  if(name==='dashboard') refreshDashboard();
}
document.querySelectorAll('[data-page]').forEach(el=>el.addEventListener('click',e=>{e.preventDefault();showPage(el.dataset.page)}));
document.querySelectorAll('[data-go]').forEach(el=>el.addEventListener('click',()=>showPage(el.dataset.go)));
$('menuToggle')?.addEventListener('click',()=>$('mainNav').classList.toggle('open'));

function renderOrders(){
  const list=$('orderList'), count=$('batchCount');
  if(count) count.textContent=`${orders.length} customer stops selected`;
  if(!list)return;
  if(!orders.length){list.innerHTML='<div class="empty-state"><span>⌖</span><b>No delivery stops yet</b><small>Add customers using the form.</small></div>';return;}
  list.innerHTML=orders.map(o=>`<div class="order-item"><span class="customer-bubble">${o.customer}</span><div class="order-info"><b>Customer ${o.customer}</b><small>${o.time_of_day} · ${o.traffic} traffic · ${o.status}</small></div><button class="remove-btn" data-remove="${o.id}">Remove</button></div>`).join('');
  list.querySelectorAll('[data-remove]').forEach(b=>b.addEventListener('click',async()=>{await api('/api/orders/'+b.dataset.remove,{method:'DELETE'});await loadOrders();toast('Order removed');}));
}
async function loadOrders(){orders=await api('/api/orders');renderOrders();refreshDashboard();}
$('orderForm')?.addEventListener('submit',async e=>{
  e.preventDefault();
  const customer=$('customerSelect').value;
  if(!customer){toast('Choose a customer location first');return;}
  try{
    await api('/api/orders',{method:'POST',body:JSON.stringify({customer,time_of_day:$('timeSelect').value,traffic:$('trafficSelect').value})});
    $('customerSelect').value=''; await loadOrders(); toast('Delivery stop added');
  }catch(err){toast(err.message);}
});
$('clearOrders')?.addEventListener('click',async()=>{await api('/api/orders',{method:'DELETE'});lastResult=null;await loadOrders();$('optimizationResult')?.classList.add('hidden');renderMap();toast('Delivery batch cleared');});
function renderMap(){
  document.querySelectorAll('.map-node[data-customer]').forEach(n=>n.classList.toggle('selected',orders.some(o=>o.customer===n.dataset.customer)));
  const list=$('mapRouteList');
  if(!list)return;
  if(!lastResult){list.innerHTML='<span class="muted">Run optimization to display a delivery route.</span>';return;}
  list.innerHTML=lastResult.route.map((p,i)=>`<div class="route-stop"><b>${i===0?'🍕':i===lastResult.route.length-1?'↩':i}.</b>${p==='Restaurant'?'Restaurant':`Customer ${p}`}</div>`).join('');
  $('mapDistance').textContent=lastResult.distance_km+' km'; $('mapTime').textContent=lastResult.eta_min+' min';
}
async function optimize(method='hill'){
  if(!orders.length){toast('Add delivery orders first');return;}
  try{
    const result=await api('/api/optimize',{method:'POST',body:JSON.stringify({ids:orders.map(o=>o.id),algorithm:method})});
    lastResult=result;
    $('optimizationResult').classList.remove('hidden');
    $('resultContent').innerHTML=`<div class="result-route">${result.route.join(' → ')}</div><div class="result-details"><div><b>${result.distance_km} km</b><small>Estimated distance</small></div><div><b>${result.eta_min} min</b><small>Estimated delivery time</small></div><div><b>${result.execution_ms} ms</b><small>Python execution</small></div></div><p class="note">Calculated by Python ${result.algorithm.toUpperCase()} engine over the sample road network.</p>`;
    renderMap();refreshDashboard();toast('Python optimization completed');
  }catch(err){toast(err.message);}
}
$('runOptimization')?.addEventListener('click',()=>optimize('hill'));
async function refreshDashboard(){
  const ids=['metricOrders']; if($(ids[0])) $('metricOrders').textContent=String(orders.length).padStart(2,'0');
  if(lastResult){$('metricDistance').innerHTML=`${lastResult.distance_km} <small>km</small>`;$('metricTime').innerHTML=`${lastResult.eta_min} <small>min</small>`;}
  const tbody=$('recentOrders');
  if(tbody) tbody.innerHTML=orders.slice(0,6).map(o=>`<tr><td>RX-${String(o.id).padStart(4,'0')}</td><td>Customer ${o.customer}</td><td>${o.traffic}</td><td>${o.time_of_day}</td><td><span class="status-badge">${o.status}</span></td></tr>`).join('') || '<tr><td colspan="5">No orders available</td></tr>';
}
$('runLab')?.addEventListener('click',async()=>{
  const method=$('algorithmChoice').value, count=Number($('stopCount').value);
  const chosen=orders.slice(0,count);
  if(!chosen.length){toast('Add orders in Delivery Orders first');showPage('orders');return;}
  try{
    const result=await api('/api/optimize',{method:'POST',body:JSON.stringify({ids:chosen.map(o=>o.id),algorithm:method})});
    $('labOutput').innerHTML=`<strong>${method.toUpperCase()} completed</strong><br>Route: ${result.route.join(' → ')}<br>Estimated route length: ${result.distance_km} km · Delivery estimate: ${result.eta_min} min · Execution: ${result.execution_ms} ms${result.explored?.length?'<br>Explored nodes: '+result.explored.join(' → '):''}`;
    toast('Python algorithm finished');
  }catch(err){toast(err.message);}
});
document.querySelectorAll('.map-node[data-customer]').forEach(n=>n.addEventListener('click',()=>{if($('customerSelect'))$('customerSelect').value=n.dataset.customer;showPage('orders');toast('Customer '+n.dataset.customer+' selected');}));

$('runPrediction')?.addEventListener('click',async()=>{
  try{
    const result=await api('/api/predict',{method:'POST',body:JSON.stringify({distance:$('predDistance').value,traffic:$('predTraffic').value,prep:$('predPrep').value,weather:$('predWeather').value,hour:new Date().getHours()})});
    $('predictionOutput').innerHTML=`<strong>Estimated delivery: ${result.eta_min} minutes</strong><br>Estimated arrival: ${result.arrival}<br><span class="muted">${result.note}</span>`;
    toast('ML prediction completed');
  }catch(err){toast(err.message);}
});

async function init(){
  const select=$('customerSelect');
  if(select) select.innerHTML='<option value="">Choose customer</option>'+Array.from('ABCDEFGHIJKLMN').map(x=>`<option value="${x}">Customer ${x}</option>`).join('');
  try{await loadOrders();renderMap();const h=await api('/api/health');document.querySelectorAll('.top-status').forEach(x=>x.innerHTML='<span class="status-dot"></span> Python system online');}
  catch(e){toast('Could not connect to Python backend');}
}
init();
