import {FaceLandmarker, FilesetResolver} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm";

const $ = id => document.getElementById(id);
const video = $("video"), ov = $("ov"), octx = ov.getContext("2d");
const cam = $("cam"), statusEl = $("status"), idle = $("idle");
const tl = $("tl"), tctx = tl.getContext("2d");

let landmarker = null, stream = null, running = false, lastVideoTime = -1;
let segs = [], t0 = 0, stateSince = 0, rawState = "none", shownState = "none", rawSince = 0;
let focusMs = 0, totalMs = 0, streakStart = null, bestMs = 0, drops = 0, lastTick = 0;
let audioCtx = null, onBreak = false, phaseEnd = 0;

const LABEL = {
  focus: ["Focused", "good"],
  away: ["Looking away", "bad"],
  closed: ["Eyes closed", "warn"],
  none: ["No face found", "bad"],
  break: ["Break time, rest your eyes", "good"]
};
const COLOR = {focus: "#1f8a70", away: "#d1495b", closed: "#e0a526", none: "#d1495b", break: "#8fa3b0"};

function fmt(ms) {
  const s = Math.floor(ms / 1000);
  return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
}

async function loadModel() {
  if (landmarker) return;
  idle.textContent = "Loading face model...";
  const fileset = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );
  landmarker = await FaceLandmarker.createFromOptions(fileset, {
    baseOptions: {
      modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
      delegate: "GPU"
    },
    runningMode: "VIDEO",
    numFaces: 1,
    outputFaceBlendshapes: true
  });
}

// Decide the state for one camera frame
function classify(res) {
  if (!res.faceLandmarks.length) return "none";
  const lm = res.faceLandmarks[0];
  const bs = {};
  (res.faceBlendshapes[0]?.categories || []).forEach(c => bs[c.categoryName] = c.score);

  // Head turn: nose position between the cheeks (0 = facing straight)
  const yaw = (lm[1].x - lm[234].x) / (lm[454].x - lm[234].x) - 0.5;
  // Head tilt up/down: nose between forehead and chin
  const pitch = (lm[1].y - lm[10].y) / (lm[152].y - lm[10].y) - 0.55;
  if (Math.abs(yaw) > +$("yawTol").value || Math.abs(pitch) > 0.17) return "away";

  // Eyes closed
  const blink = ((bs.eyeBlinkLeft || 0) + (bs.eyeBlinkRight || 0)) / 2;
  if (blink > 0.6) return "closed";

  // Eye gaze direction
  const gx = ((bs.eyeLookOutLeft || 0) + (bs.eyeLookInRight || 0)
            - (bs.eyeLookInLeft || 0) - (bs.eyeLookOutRight || 0)) / 2;
  const down = ((bs.eyeLookDownLeft || 0) + (bs.eyeLookDownRight || 0)) / 2;
  const up = ((bs.eyeLookUpLeft || 0) + (bs.eyeLookUpRight || 0)) / 2;
  if (Math.abs(gx) > 0.55 || down > 0.65 || up > 0.7) return "away";

  return "focus";
}
function beep(freq, dur) {
  if (!$("sound").checked || !audioCtx) return;
  const o = audioCtx.createOscillator(), g = audioCtx.createGain();
  o.frequency.value = freq;
  g.gain.value = 0.15;
  o.connect(g);
  g.connect(audioCtx.destination);
  o.start();
  o.stop(audioCtx.currentTime + dur);
}

function pomoTick(now) {
  let left = phaseEnd - now;
  if (left <= 0) {
    onBreak = !onBreak;
    const mins = +$(onBreak ? "breakMin" : "focusMin").value || 1;
    phaseEnd = now + mins * 60000;
    left = phaseEnd - now;
    beep(880, 0.4);
    if (onBreak) setShown("break", now);
    else { rawState = "none"; rawSince = now; }
  }
  $("pomo").textContent = fmt(left);
  $("pomoLabel").textContent = onBreak ? "Break time left" : "Focus time left";
}

function loadHistory() {
  try { return JSON.parse(localStorage.getItem("sessions") || "[]"); }
  catch (e) { return []; }
}

function showToday() {
  const today = new Date().toLocaleDateString("en-CA");
  const list = loadHistory().filter(s => s.day === today);
  if (!list.length) { $("today").textContent = "No sessions today yet."; return; }
  const total = list.reduce((a, s) => a + s.ms, 0);
  const focus = list.reduce((a, s) => a + s.focusMs, 0);
  const drifts = list.reduce((a, s) => a + s.drops, 0);
  $("today").innerHTML = `<b>${list.length}</b> sessions, <b>${fmt(total)}</b> tracked, <b>${Math.round(focus / total * 100)}%</b> focused, <b>${drifts}</b> drifts`;
}

function drawChart() {
  const c = $("chart"), ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  const list = loadHistory().slice(0, 10).reverse();
  if (!list.length) return;
  const gap = 12, w = (c.width - gap * (list.length + 1)) / list.length;
  list.forEach((s, i) => {
    const h = s.pct / 100 * (c.height - 40);
    const x = gap + i * (w + gap), y = c.height - 20 - h;
    ctx.fillStyle = s.pct >= 80 ? "#1f8a70" : s.pct >= 50 ? "#e0a526" : "#d1495b";
    ctx.fillRect(x, y, w, h);
    ctx.fillStyle = "#cfeff5";
    ctx.font = "14px Georgia";
    ctx.textAlign = "center";
    ctx.fillText(s.pct + "%", x + w / 2, y - 4);
    ctx.fillText(i + 1, x + w / 2, c.height - 4);
  });
}

function showHistory() {
  const list = loadHistory();
  $("history").innerHTML = list.length
    ? list.slice(0, 10).map(s => `<li>${s.date}: ${s.time} long, ${s.pct}% focused, ${s.drops} drifts, best streak ${s.best}</li>`).join("")
    : "<li>No sessions yet.</li>";
  showToday();
  drawChart();
}


function saveSession() {
  if (totalMs < 5000) return;
  const now = performance.now();
  const list = loadHistory();
  list.unshift({
    date: new Date().toLocaleString(),
    time: fmt(totalMs),
    pct: Math.round(focusMs / totalMs * 100),
    drops: drops,
    best: fmt(Math.max(bestMs, streakStart !== null ? now - streakStart : 0))
  });
  localStorage.setItem("sessions", JSON.stringify(list.slice(0, 10)));
  showHistory();
}
function setShown(next, now) {
  if (next === shownState) return;
  if (shownState === "focus" && next !== "focus") {
    if (next !== "break") { drops++; beep(440, 0.3); }
    if (streakStart !== null) bestMs = Math.max(bestMs, now - streakStart);
    streakStart = null;
  }
  if (next === "focus") streakStart = now;
  segs.push({s: shownState, a: stateSince, b: now});
  shownState = next;
  stateSince = now;
  const [txt, cls] = LABEL[next];
  statusEl.textContent = txt;
  statusEl.className = "status " + cls;
  cam.className = "cam " + cls;
}

function drawTimeline(now) {
  tctx.clearRect(0, 0, tl.width, tl.height);
  const span = Math.max(now - t0, 1);
  const all = segs.concat([{s: shownState, a: stateSince, b: now}]);
  for (const g of all) {
    tctx.fillStyle = COLOR[g.s] || "#cfd8df";
    tctx.fillRect((g.a - t0) / span * tl.width, 0,
                  Math.max((g.b - g.a) / span * tl.width, 1), tl.height);
  }
}

function updateStats(now) {
  $("pct").textContent = (totalMs ? Math.round(focusMs / totalMs * 100) : 0) + "%";
  const cur = streakStart !== null ? now - streakStart : 0;
  $("streak").textContent = fmt(cur);
  $("best").textContent = fmt(Math.max(bestMs, cur));
  $("drops").textContent = drops;
}

function drawEyes(res) {
  ov.width = video.videoWidth;
  ov.height = video.videoHeight;
  octx.clearRect(0, 0, ov.width, ov.height);
  if (!res.faceLandmarks.length) return;
  octx.fillStyle = "rgba(255,255,255,.7)";
  for (const i of [33, 133, 159, 145, 362, 263, 386, 374, 468, 473]) {
    const p = res.faceLandmarks[0][i];
    if (!p) continue;
    octx.beginPath();
    octx.arc(p.x * ov.width, p.y * ov.height, 3, 0, 7);
    octx.fill();
  }
}

function loop() {
  if (!running) return;
 const now = performance.now();
  pomoTick(now);
  if (!onBreak && video.currentTime !== lastVideoTime && video.readyState >= 2) {
    lastVideoTime = video.currentTime;
    const res = landmarker.detectForVideo(video, now);
    drawEyes(res);
    const s = classify(res);
    if (s !== rawState) { rawState = s; rawSince = now; }
    // Looking away only counts after the delay. Coming back is instant.
    const needed = s === "focus" ? 0 : +$("delay").value * 1000;
    if (now - rawSince >= needed) setShown(s, now);
    const dt = now - lastTick;
    totalMs += dt;
    if (shownState === "focus") focusMs += dt;
  }
  lastTick = now;
  updateStats(now);
  drawTimeline(now);
  requestAnimationFrame(loop);
}

function resetStats() {
  segs = []; focusMs = 0; totalMs = 0; streakStart = null; bestMs = 0; drops = 0;
  t0 = performance.now();
  stateSince = t0; lastTick = t0; rawSince = t0;
  shownState = "none"; rawState = "none";
  updateStats(t0);
  tctx.clearRect(0, 0, tl.width, tl.height);
  onBreak = false;
  phaseEnd = t0 + (+$("focusMin").value || 25) * 60000;
}

$("start").onclick = async () => {
  try {
    await loadModel();
    stream = await navigator.mediaDevices.getUserMedia({
      video: {width: 640, height: 480, facingMode: "user"}
    });
    video.srcObject = stream;
    await video.play();
    idle.style.display = "none";
    resetStats();
    running = true;
    $("start").disabled = true;
    $("stop").disabled = false;
    statusEl.textContent = "Looking for your face...";
    loop();
  } catch (e) {
    idle.style.display = "grid";
    idle.textContent = "Could not start: " + (e.message || e.name) +
      ". Allow camera access and use localhost or https.";
  }
};

$("stop").onclick = () => {
  saveSession();
  running = false;
  stream?.getTracks().forEach(t => t.stop());
  video.srcObject = null;
  octx.clearRect(0, 0, ov.width, ov.height);
  idle.style.display = "grid";
  idle.textContent = "Session stopped. Press Start to begin again.";
  statusEl.textContent = "Not running";
  statusEl.className = "status";
  cam.className = "cam";
  $("start").disabled = false;
  $("stop").disabled = true;
};

$("reset").onclick = resetStats;
showHistory();