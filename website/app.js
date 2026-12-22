'use strict';
const $ = selector => document.querySelector(selector);
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const portrait = matchMedia('(max-aspect-ratio: 9/10)');
const screenEl = $('.screen');
const player = $('#spotlight');
const wall = $('#wall');
const duel = $('#duel');
const mosaic = $('#mosaic');
const playback = $('#playback');
const advance = $('.advance');
const sample = $('#sample');
const lean = navigator.connection?.saveData || reduced.matches;
const clean = new URLSearchParams(location.search).get('wall') === 'clean';
if (clean) screenEl.classList.add('plain');
let paused = lean;
let visible = false;
let showingGrid = false;
let framePending = false;
let viewWidth = 0, viewHeight = 0, targetWidth = 0, targetHeight = 0;
let cropRatio = 1;
const clamp = x => Math.max(0, Math.min(1, x));
const ease = x => x*x*(3-2*x);

function mediaUrl(key, extension) {
  const version = key === 'breakfast' ? '?v=tt-rtc-autohorizon-1' : '';
  return 'assets/media/' + key + '.' + extension + version;
}

// Load just one rendition. Both orientations share the same match timestamps.
function setClip(el, key, keepPosition=false, fallback=false) {
  const t = keepPosition ? el.currentTime : 0;
  const hd = !fallback && !navigator.connection?.saveData &&
    (key === 'duel' || key === 'duel-portrait');
  const rendition = hd ? key + '-hd' : key;
  el.onerror = hd ? () => {
    // Some hardware decoders only support frames up to 1920 by 1080.
    const resume = !el.paused;
    setClip(el, key, true, true);
    if (el === duel) syncPlayback();
    else if (resume) el.play().catch(() => {});
  } : null;
  el.poster = mediaUrl(rendition, 'jpg');
  el.src = mediaUrl(rendition, 'mp4');
  el.muted = true;
  el.defaultPlaybackRate = 1;
  el.playbackRate = 1;
  if (t > 0) el.currentTime = t;
}
function refreshClips() {
  const suffix = portrait.matches ? '-portrait' : '';
  setClip(duel, 'duel' + suffix, true);
  setClip(mosaic, 'wall' + suffix, true);
  if (!lean) mosaic.preload = 'metadata';
  syncPlayback();
}
function showPlaying() {
  const on = !duel.paused || !mosaic.paused;
  playback.classList.toggle('playing', on);
  playback.setAttribute('aria-label', on ? 'Pause videos' : 'Play videos');
}
function setPlaying(el, play) {
  if (!play) el.pause();
  else if (el.paused) el.play().catch(showPlaying);
}
function syncPlayback() {
  const play = visible && !paused && !document.hidden;
  setPlaying(duel, play);
  setPlaying(mosaic, play && showingGrid);
}
for (const el of [duel,mosaic]) {
  el.addEventListener('playing', showPlaying);
  el.addEventListener('pause', showPlaying);
}
duel.addEventListener('timeupdate', () => {
  const progress = duel.duration ? duel.currentTime / duel.duration : 0;
  $('.progress').style.strokeDashoffset = 1 - progress;
});
playback.onclick = () => {
  paused = !duel.paused || !mosaic.paused;
  syncPlayback();
};

// The same video element plays throughout the pullback. Only its viewport changes.
// The remaining tiles share one video clock and one decoder.
function measure() {
  viewWidth = screenEl.clientWidth;
  viewHeight = screenEl.clientHeight;
  cropRatio = portrait.matches ? 3 : 5;
  const ratio = portrait.matches ? 960/1620 : 16/9;
  targetWidth = Math.max(viewWidth,viewHeight*ratio);
  targetHeight = targetWidth / ratio;
  paint();
}
function paint() {
  framePending = false;
  const y = -screenEl.parentElement.getBoundingClientRect().top;
  const travel = clamp(y / Math.max(1,viewHeight));
  const active = y > -viewHeight && y < screenEl.parentElement.offsetHeight-viewHeight*.1;
  const inGrid = travel > .001;
  if (active !== visible || inGrid !== showingGrid) {
    visible = active;
    showingGrid = inGrid;
    if (visible) sample.pause();
    syncPlayback();
  }
  if (!visible) return;
  const p = reduced.matches ? (travel >= .45 ? 1 : 0) : ease(clamp(travel/.91));
  const title = reduced.matches ? p : ease(clamp((travel-.62)/.32));
  screenEl.style.setProperty('--label',title);
  const toProject = travel >= .65;
  const next = toProject ? '#project' : '#gallery';
  if (advance.getAttribute('href') !== next) {
    advance.href = next;
    advance.setAttribute('aria-label',toProject ? 'Explore the project' : 'Reveal the robot video wall');
  }
  // Keep the full game legible on square displays as well as widescreen monitors.
  const fullW = Math.min(viewWidth,viewHeight*(portrait.matches ? .515 : 2.45));
  const fullH = Math.min(viewHeight,viewWidth/(portrait.matches ? .46 : 1.62));
  const w = fullW * Math.pow(targetWidth/(cropRatio*fullW),p);
  const h = fullH * Math.pow(targetHeight/(cropRatio*fullH),p);
  wall.classList.toggle('active',p>0);
  if (p>0) {
    wall.style.width = (w*cropRatio)+'px';
    wall.style.height = (h*cropRatio)+'px';
  }
  // Avoid scaling the full-size video by a fractional pixel. Overlap only in the grid.
  const overlap = p > 0 ? 1 : 0;
  player.style.width = (w+overlap)+'px';
  player.style.height = (h+overlap)+'px';
  player.style.backgroundColor = '#07090b';
}
function repaint() {
  if (!framePending) {
    framePending = true;
    requestAnimationFrame(paint);
  }
}
window.addEventListener('scroll',repaint,{passive:true});
new ResizeObserver(measure).observe(screenEl);
window.addEventListener('pageshow',measure);
document.addEventListener('visibilitychange',()=>{
  if (document.hidden) sample.pause();
  syncPlayback();
});
portrait.addEventListener('change',refreshClips);
reduced.addEventListener('change',()=>{paused=reduced.matches;syncPlayback();measure();});
refreshClips();
measure();

const demos = [
  ['breakfast','Breakfast preparation','1:21','Two Flexiv arms use TT-RTC + AutoHorizon to serve toast, an egg, an apple and milk.'],
  ['duel','Human vs. robot','0:32','One 30-second Grid Shot match. The human on the left and the robot on the right each aim by moving a physical mouse.'],
  ['convey','Conveyor pickup','0:09','The gripper intercepts a moving block on a conveyor and transfers it to the table.'],
  ['stack','Block stacking','0:24','The arms stack three blocks and release the top block.'],
  ['coin','Coin insertion','0:19','One gripper passes a coin to the other for insertion into the slot.'],
  ['bottle','Bottle transfer','0:24','The arms pick up the bottles and drop them into the blue bin.'],
  ['clock','Clock button','0:04','The gripper reaches for the button on a rotating clock.']
];
function select(group, button) {
  group.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b===button));
}
function selectDemo(index,play) {
  const [key,label,,note] = demos[index];
  const button = $('#choices').children[index];
  select($('#choices'),button);
  $('#sample-name').textContent = label;
  $('#sample-note').textContent = note+(index>1 ? ' YAM · π₀.₅ · TT-RTC + AHS.' : '');
  sample.setAttribute('aria-label',label);
  setClip(sample,key);
  if (play) sample.play().catch(()=>{ /* Native controls remain available. */ });
}
demos.forEach(([key,label,duration],i)=>{
  const button = document.createElement('button');
  button.type = 'button';
  button.innerHTML = '<img loading="lazy" src="'+mediaUrl(key,'jpg')+'" alt=""><span>'+label+'<small>'+duration+'</small></span>';
  button.onclick = () => selectDemo(i,true);
  $('#choices').append(button);
});
selectDemo(0,false);
sample.addEventListener('play',()=>{
  duel.pause(); mosaic.pause();
});
new IntersectionObserver(entries=>{
  if (!entries[0].isIntersecting && !document.fullscreenElement && !sample.webkitDisplayingFullscreen) sample.pause();
}).observe(sample);

const configurations = {
  local:['Local policy','π₀.₅','Run a local policy','Each prediction supplies 50 actions. In this configuration, the robot completes the sequence before asking for the next one.'],
  hosted:['Hosted API','Dream-1','Call a hosted model','The client sends camera images to Dream-1. The runtime plays the 48 actions returned by the API on the same robot.'],
  agent:['Agent + skill','RPent + π₀.₅','Give a policy to an agent','RPent picks a subtask and calls the policy for a limited number of actions. It then checks a fresh image before deciding what to do next.'],
  ora:['Omni-action','Ora','Schedule short predictions','Ora returns five actions at a time. Its first action is due five policy steps after the observation. The runtime accounts for that delay once.']
};
$('.paths').addEventListener('click',e=>{
  const b=e.target.closest('button');
  if (!b) return;
  select($('.paths'),b);
  const config=configurations[b.dataset.mode];
  ['model-type','model-name','decision-label','decision-info'].forEach((id,i)=>$('#'+id).textContent=config[i]);
});

const robots = [
  ['yam','YAM','The CAN driver supports single-arm and dual-arm stations.','yam'],
  ['franka','Franka FR3','The Franka driver uses FCI through Franky. A Robotiq gripper can be configured separately.','franka'],
  ['tianji','Tianji M6','The Tianji driver supports a dual-arm setup. The illustration shows Wuji hands. The documented station uses TacCap grippers.','tianji'],
  ['flexiv','Flexiv Rizon','The Flexiv RDK driver supports a dual-arm Rizon 4s station.','flexiv'],
  ['arx','ARX X5','The ARX X5 adapter is experimental and connects over CAN.','arx_x5'],
  ['piper','PiPER','The PiPER adapter is experimental and connects over CAN.','piper'],
  ['realman','RealMan RM65','The RM65 example uses point-to-point joint control for a six-axis arm.','realman'],
  ['ur5e','UR5e'],['xarm7','xArm 7'],['so101','SO-101']
];
function chooseRobot(i) {
  const [,label,info,driver] = robots[i];
  select($('.lineup'),$('.lineup').children[i]);
  $('#arm-name').textContent=label;
  $('#arm-info').textContent=info || 'An example of a different arm design. This model needs a separate adapter before it can run with ManiMux.';
  const link=$('#arm-doc');
  link.href=driver?'https://github.com/SII-LiuLab/manimux/tree/main/manimux/embodiments/arm/'+driver:'ManiMux.pdf#page=3';
  link.textContent=driver?'View driver ↗':'See report ↗';
}
robots.forEach(([key,label],i)=>{
  const b=document.createElement('button');
  b.type='button';
  b.innerHTML='<img loading="lazy" src="assets/robots/'+key+'.png" alt="">'+label;
  b.onclick=()=>chooseRobot(i);
  $('.lineup').append(b);
});
chooseRobot(0);

const zoom=['none','scale(3.62)','translate(-50%, -23%) scale(2)','none'];
$('.stages').addEventListener('click',e=>{
  const b=e.target.closest('button');
  if (!b) return;
  select($('.stages'),b);
  $('.review').hidden = b.dataset.view !== '3';
  $('.dashboard').style.opacity = b.dataset.view === '3' ? 0 : 1;
  $('#gui-view').style.setProperty('--focus',zoom[b.dataset.view]);
});
const menu = $('.menu-toggle');
function toggleMenu(open) {
  menu.setAttribute('aria-expanded', open);
  $('.menu').classList.toggle('open',open);
}
menu.onclick = () => toggleMenu(menu.getAttribute('aria-expanded')!=='true');
document.addEventListener('click',e=>{ if (!menu.contains(e.target)) toggleMenu(false); });
document.addEventListener('keydown',e=>{
  if(e.key==='Escape' && menu.getAttribute('aria-expanded')==='true') {
    toggleMenu(false);
    menu.focus();
  }
});

// The 30 Hz example from the report, using exact deadlines before rounding the text.
const delay = $('#delay');
for(const row of [$('#earlier'),$('#later')]){
  for(let t=0;t<10;t++) row.append(document.createElement('span'));
}
function updateHandoff() {
  const ms=delay.valueAsNumber;
  const expired=Math.ceil(ms*30/1000);
  const deadline=Math.round(expired*1000/30);
  $('#delay-value').textContent=ms+' ms';
  delay.setAttribute('aria-valuetext',ms+' milliseconds');
  Array.from($('#earlier').children).forEach((slot,i)=>slot.classList.toggle('used',i<expired));
  Array.from($('#later').children).forEach((slot,i)=>slot.classList.toggle('used',i>=expired));
  $('#handoff').textContent = expired===0 ?
    'The first new action can run immediately.' :
    'Skip '+expired+' expired '+(expired===1?'target':'targets')+'. Switch to the new plan at '+deadline+' ms.';
}
delay.addEventListener('input',updateHandoff);
updateHandoff();
const links = Array.from(document.querySelectorAll('.menu a[href^="#"]'));
const observer = new IntersectionObserver(entries=>{
  for (const item of entries) {
    if (item.isIntersecting) links.forEach(a=>a.classList.toggle('here',a.hash==='#'+item.target.id));
  }
},{rootMargin:'-12% 0px -55% 0px'});
links.forEach(a=>observer.observe($(a.hash)));
