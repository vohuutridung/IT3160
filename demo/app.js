const $ = id => document.getElementById(id)
const offline = window.bundle
let setup, pos, selected, mode=0, moves=[], records=[], ply=0, timer, busy=false
let matchMoves=[], matchState, running=false, pending
const record = () => records[+$('game').value]
const tabs = [...document.querySelectorAll('nav button')]
const labels = {vs_greedy:'Greedy',vs_random:'Random',vs_sf_d1:'Stockfish · Depth 1',
  'vs_sf_elo1320_t0.05':'Stockfish · Elo 1320','vs_sf_elo1500_t0.05':'Stockfish · Elo 1500'}
function options(el, pairs){
  el.replaceChildren(...pairs.map(([value,name])=>new Option(name,value)))
}
async function get(url, body){
  const res=await fetch(url, body && {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})
  const data=await res.json()
  if(!res.ok) throw Error(data.error || 'Không tải được dữ liệu')
  return data
}
function stop(){
  running=false
  clearTimeout(pending)
  $('start').textContent=matchMoves.length?'Tiếp tục':'Bắt đầu'
  clearInterval(timer)
  timer=null
  $('play').textContent='Phát'
}
async function run(fn){
  if(busy) return
  busy=true
  $('error').textContent=''
  try{await fn()}catch(e){stop();$('error').textContent=e.message}
  finally{busy=false}
}
function square(name,rank,file,last){
  const cell=document.createElement('button')
  cell.setAttribute('aria-label',name)
  if((rank+file)%2) cell.classList.add('dark')
  if(last.includes(name)) cell.classList.add('last')
  if(name===selected) cell.classList.add('chosen')
  if(selected && Object.keys(pos.legal).some(m=>m.startsWith(selected+name))) cell.classList.add('target')
  cell.innerHTML=(setup.icons[pos.pieces[name]]||'')+
    (!file?'<small>'+rank+'</small>':'')+(rank===1?'<small class="file">'+name[0]+'</small>':'')
  cell.onclick=()=>run(async()=>{
    if(mode>=2 || records.length || offline || pos.result) return
    const choices=Object.keys(pos.legal).filter(m=>m.startsWith(selected+name))
    if(choices.length){
      const suffix=choices.length>1?(prompt('Phong cấp · q Hậu, r Xe, b Tượng, n Mã','q')||'').toLowerCase():''
      if(choices.includes(selected+name+suffix)) await push(selected+name+suffix)
    }else{
      selected=Object.keys(pos.legal).some(m=>m.startsWith(name))?name:null
      board()
    }
  })
  return cell
}
function board(){
  const last=(mode===3?matchMoves:records.length?record().moves.slice(0,ply):moves).at(-1)||''
  $('board').replaceChildren()
  for(let r=8;r;r--) for(let f=0;f<8;f++) $('board').append(square('abcdefgh'[f]+r,r,f,last))
}
function plane(){
  const values=pos.planes[+$('channel').value].flat()
  $('matrix').innerHTML=values.map(v=>'<span class="'+(v?'one':'')+'">'+v+'</span>').join('')
  $('view').textContent=pos.white?'Góc nhìn Trắng · giữ nguyên bàn cờ':'Góc nhìn Đen · xoay bàn cờ 180°'
}
function action(){
  const id=pos.legal[$('move').value]?.[1]
  $('formula').textContent=id==null?'Ván đã kết thúc':'ID = '+Math.floor(id/64)+' × 64 + '+id%64+' = '+id+' (plane × 64 + ô xuất phát đã chuẩn hóa)'
}
function draw(){
  selected=null
  board()
  const end=records.length && ply===record().moves.length
  $('turn').textContent=pos.result?'Kết quả · '+pos.result:end?'Hết bản ghi':('Lượt '+(pos.white?'Trắng':'Đen')+(pos.check?' · Đang bị chiếu':''))
  const legal=Object.keys(pos.legal)
  $('legal').textContent=legal.length
  $('mask').textContent=(4672-legal.length).toLocaleString('vi')
  $('history').textContent=pos.history.join('  ')||'Chưa có nước đi'
  $('history').scrollTop=$('history').scrollHeight
  $('undo').disabled=!moves.length
  $('ai').disabled=!pos.top.length
  $('pred').replaceChildren()
  if(!setup.ai || pos.result) $('pred').textContent=pos.result?'Ván đã kết thúc.':'Chưa nạp AI. Bạn có thể đi cả hai bên, xem mã hóa hoặc phát lại ván đấu.'
  for(const [uci,p] of pos.top){
    const btn=document.createElement('button')
    btn.style.setProperty('--p',100*p+'%')
    btn.innerHTML='<span>'+pos.legal[uci][0]+' · '+uci+'</span><span>'+(100*p).toFixed(2)+'%</span>'
    btn.onclick=()=>run(()=>push(uci))
    $('pred').append(btn)
  }
  options($('move'),legal.map(m=>[m,pos.legal[m][0]+' · '+m]))
  const suggested=records.length?record().moves[ply]:pos.top[0]?.[0]
  if(suggested && pos.legal[suggested]) $('move').value=suggested
  action()
  plane()
  if(records.length){
    $('seek').max=record().moves.length
    $('seek').value=ply
    $('count').textContent=ply+' / '+$('seek').max
    $('next').disabled=!!end
    $('back').disabled=!ply
    if(end) stop()
  }
}
async function refresh(seq=moves){
  if(records.length){
    pos=offline?record().frames[ply]:await get('/position',{fen:record().fen,moves:record().moves.slice(0,ply)})
  }else{
    pos=await get('/position',{moves:seq})
    moves=seq
  }
  draw()
}
async function push(uci){
  await refresh([...moves,uci])
  if($('auto').checked && !pos.white && pos.top.length) await refresh([...moves,pos.top[0][0]])
}
async function loadGames(){
  const folder=$('folder').value
  records=offline?offline.games[folder]:await get('/games/'+folder)
  options($('game'),records.map((g,i)=>[i,'Ván '+(g.round||i+1)+' · '+g.label]))
  $('game').value=folder==='vs_greedy' && !offline?5:0
  ply=0
}
async function switchTab(i){
  stop()
  mode=i
  tabs.forEach((b,j)=>b.classList.toggle('active',i===j))
  ;['live','explore','replay','arena'].forEach((id,j)=>$(id).hidden=i!==j)
  if(i===2 && !records.length) await loadGames()
  if(i===0 || i===3) records=[]
  $('transport').hidden=!records.length
  $('controls').hidden=!!records.length || i===3
  $('reset').hidden=!!records.length
  if(i===3) return showMatch()
  await refresh()
}
function step(n){
  return run(async()=>{
    ply=Math.max(0,Math.min(n,record().moves.length))
    await refresh()
  })
}
run(async()=>{
  setup=offline||await get('/setup')
  $('status').textContent=setup.ai?'● ResNet · CPU':offline?'Bản ghi ngoại tuyến':'Chưa nạp AI'
  $('autoBox').hidden=$('ai').hidden=!setup.ai
  $('auto').checked=setup.ai
  tabs[0].hidden=!!offline
  tabs[3].hidden=!setup.ai
  $('sf').disabled=!setup.stockfish
  $('install').hidden=!!setup.stockfish
  $('side').onchange=$('opponent').onchange=()=>run(newMatch)
  $('single').onclick=()=>run(advance)
  $('start').onclick=()=>{
    if(running){stop();updateButtons();return}
    if(busy || pos.result) return
    running=true
    tick()
  }
  tabs.forEach((b,i)=>b.onclick=()=>run(()=>switchTab(i)))
  options($('folder'),setup.folders.map(f=>[f,labels[f]||f]))
  const pieces=['Tốt','Mã','Tượng','Xe','Hậu','Vua']
  const channels=['bên đi','đối thủ'].flatMap(side=>pieces.map(p=>p+' · '+side))
  channels.push('Nhập thành phải · bên đi','Nhập thành trái · bên đi','Nhập thành phải · đối thủ','Nhập thành trái · đối thủ','Bắt tốt qua đường')
  options($('channel'),channels.map((c,i)=>[i,'Kênh '+i+' · '+c]))
  $('channel').onchange=plane
  $('move').onchange=action
  $('reset').onclick=()=>run(mode===3?newMatch:()=>refresh([]))
  $('undo').onclick=()=>run(()=>refresh(moves.slice(0,$('auto').checked && pos.white?-2:-1)))
  $('ai').onclick=()=>run(()=>push(pos.top[0][0]))
  $('folder').onchange=()=>run(async()=>{stop();await loadGames();await refresh()})
  $('game').onchange=()=>{stop();step(0)}
  $('seek').onchange=()=>{stop();step(+$('seek').value)}
  $('back').onclick=()=>{stop();step(ply-1)}
  $('next').onclick=()=>{stop();step(ply+1)}
  $('play').onclick=()=>{
    if(timer) return stop()
    if(ply===record().moves.length) step(0)
    $('play').textContent='Dừng'
    timer=setInterval(()=>step(ply+1),850)
  }
  await switchTab(offline?2:setup.ai?0:1)
})

function updateButtons(){
  $('start').disabled=$('single').disabled=!!pos.result
  $('single').disabled ||= running
  $('start').textContent=running?'Tạm dừng':pos.result?'Kết thúc':matchMoves.length?'Tiếp tục':'Bắt đầu'
  for(const id of ['side','opponent']) $(id).disabled=!!matchMoves.length || running
}
async function newMatch(){
  stop()
  matchMoves=[]
  matchState=null
  $('rankings').replaceChildren()
  $('rankTitle').textContent='Top 5 gần nhất của ResNet'
  await showMatch()
}
async function showMatch(){
  matchState ??= await get('/position',{moves:[]})
  pos=matchState
  draw()
  const white=$('side').value==='white'
  const rival=$('opponent').selectedOptions[0].text.split(' ·')[0]
  const name=turn=>turn===white?'ResNet':rival
  if(pos.result){
    stop()
    $('turn').textContent=pos.result==='1/2-1/2'?'Hòa · ½–½':name(pos.result==='1-0')+' thắng · '+pos.result
  }else $('turn').textContent+=' · '+name(pos.white)
  $('lastMove').textContent=matchMoves.length?
    'Lượt '+matchMoves.length+' · '+name(!pos.white)+' đi '+pos.history.at(-1):'Ván mới từ thế cờ ban đầu'
  if(pos.modelTurn){
    $('rankTitle').textContent='ResNet · Top 5 trước nước '+pos.history.at(-1)
    $('rankings').replaceChildren()
    for(const [san,p] of pos.ranking){
      const row=document.createElement('div')
      row.textContent=san+'    '+(100*p).toFixed(1)+'%'
      row.style.setProperty('--p',100*p+'%')
      if(san===pos.history.at(-1)) row.className='played'
      $('rankings').append(row)
    }
  }
  updateButtons()
}
async function advance(){
  if(mode!==3 || pos.result) return
  $('side').disabled=$('opponent').disabled=true
  try{
    matchState=await get('/match',{moves:matchMoves,white:$('side').value==='white',opponent:$('opponent').value})
    matchMoves.push(matchState.uci)
    await showMatch()
  }catch(e){stop();updateButtons();throw e}
}
async function tick(){
  if(!running || mode!==3) return
  updateButtons()
  await run(advance)
  if(running && mode===3) pending=setTimeout(tick,+$('speed').value)
}
