let state = null;
let currentTime = 0;
let playing = false;
let playTimer = null;
let frameToken = 0;
let mode = "calib";
let editingId = null;
let landing = null;
let shownVideo = "";

const $ = (id) => document.getElementById(id);

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));
}

function clock(seconds) {
  const safe = Math.max(0, Number(seconds) || 0);
  const min = Math.floor(safe / 60);
  const sec = (safe - min * 60).toFixed(1).padStart(4, "0");
  return String(min).padStart(2, "0") + ":" + sec;
}

async function api(url, options) {
  const response = await fetch(url, options);
  const text = await response.text();
  let data = {};
  if (text) {
    try { data = JSON.parse(text); } catch (err) { data = { error: "服务器返回了无法识别的内容。" }; }
  }
  if (!response.ok) throw new Error(data.error || "这一步没有成功。");
  return data;
}

function say(text, bad) {
  const node = $("message");
  node.textContent = text || "";
  node.style.color = bad ? "#8f1d1d" : "#8a4b08";
}

async function refresh() {
  state = await api("/api/state");
  render();
}

function videoOf() {
  return state && state.video && !state.video.missing ? state.video : null;
}

function render() {
  const video = videoOf();
  $("syntheticBanner").hidden = !(state && state.synthetic);
  $("empty").hidden = !!video;
  $("frame").hidden = !video;
  $("slider").disabled = !video;
  $("time").disabled = !video;
  $("relinkBox").hidden = !(state && state.video && state.video.missing);
  if (video) {
    $("videoMeta").textContent = `${video.basename}，${video.width}×${video.height}，${video.fps} 帧/秒，时长 ${video.duration_s} 秒。文件只在这台电脑上。`;
    $("time").max = video.duration_s;
    const signature = video.path + ":" + video.duration_s;
    if (signature !== shownVideo) {
      shownVideo = signature;
      seek(0);
    }
  } else if (state && state.video && state.video.missing) {
    $("videoMeta").textContent = "会话已打开，但视频文件不在原来的位置：" + (state.video.basename || "");
    shownVideo = "";
    $("frame").hidden = true;
    $("empty").hidden = false;
  } else {
    $("videoMeta").textContent = "尚未导入。";
    shownVideo = "";
  }
  $("label").value = state.player.label || "指定球员";
  renderCalibration();
  renderTracks();
  renderLists();
  renderEvents();
  draw();
  loadReports();
}

function renderCalibration() {
  const draft = state.calibration_draft || [];
  const calib = state.calibration;
  const count = calib && calib.points ? calib.points.length : draft.length;
  const names = ["近端底线左角", "近端底线右角", "远端底线右角", "远端底线左角"];
  let text = count ? `已点 ${count} 个：` + names.slice(0, count).join("、") + "。" : "还没有点。请按 1 到 4 的顺序点在画面上。";
  if (calib && calib.message) text += " " + calib.message;
  if (calib && calib.confirmed) text += calib.override_warning ? " 已在警告下确认，场地坐标只作估计。" : " 已确认。";
  $("calibStatus").textContent = text;
  $("overrideWrap").hidden = !(calib && calib.ok && !calib.reliable);
  $("modeHint").textContent = modeText();
}

function modeText() {
  if (mode === "foot") return "纠正模式：在画面上点这个人的脚底。点一次记一个人工脚点。";
  if (mode === "landing") return "落点模式：在画面上点你认为球落地的位置。这是人工标注，映不到场地就请标成未知。";
  if (mode === "select") return "选择模式：点一个框，把它加入或移出指定球员。";
  return "标定模式：按近左、近右、远右、远左点四个单打场角。";
}

function renderTracks() {
  const tracking = state.tracking || {};
  $("progressWrap").hidden = tracking.status !== "running";
  if (tracking.status === "running") {
    $("progress").innerHTML = `<span style="width:${Math.round((tracking.progress || 0) * 100)}%"></span>`;
    $("progressText").textContent = tracking.message || "正在检测…";
  }
  const bits = [];
  if (tracking.note) bits.push(tracking.note);
  if (tracking.warning) bits.push(tracking.warning);
  if (tracking.message && tracking.status !== "running") bits.push(tracking.message);
  $("trackNote").textContent = bits.join(" ");
  const chosen = new Set(state.player.track_ids || []);
  const tracks = tracking.tracks || [];
  if (!tracks.length) {
    $("trackList").innerHTML = "<p class=\"meta\">还没有编号。</p>";
    return;
  }
  $("trackList").innerHTML = tracks.map((track) => {
    const on = chosen.has(track.id);
    return `<div class="track">
      <strong>#${track.id}</strong>
      <span class="badge ${on ? "ok" : ""}">${on ? "已选" : "未选"}</span>
      <div>${track.t_first} 秒 – ${track.t_last} 秒，检测 ${track.sample_count} 次，低置信 ${track.low_conf_count} 次，漏检或遮挡约 ${track.miss_count} 次，置信度中位 ${track.median_conf ?? "无"}。</div>
      <div class="meta">漏检示例（这些时刻没有脚点）：${(track.miss_examples || []).join("、") || "无"}</div>
      <button type="button" data-track="${track.id}">${on ? "移出指定球员" : "选为指定球员"}</button>
      <button type="button" class="ghost" data-jump="${track.t_first}">跳到出现的时间</button>
    </div>`;
  }).join("");
}

function renderLists() {
  const exclusions = state.player.exclusions || [];
  $("exclusionList").innerHTML = exclusions.length ? exclusions.map((item, index) =>
    `<div class="track">${item.t0}–${item.t1} 秒 ${esc(item.note || "")}
      <button type="button" class="ghost" data-ex="${index}">删除这段排除</button></div>`
  ).join("") : "<p class=\"meta\">没有排除的时间段。</p>";
  const manuals = state.player.manual_points || [];
  $("manualList").innerHTML = manuals.length ? manuals.map((item, index) =>
    `<div class="track">人工脚点 ${item.t} 秒
      <button type="button" class="ghost" data-jump="${item.t}">查看</button>
      <button type="button" class="ghost" data-manual="${index}">删除</button></div>`
  ).join("") : "<p class=\"meta\">没有人工脚点。</p>";
  const confirmed = state.player.confirmed ? "指定球员已确认。" : "指定球员还没确认。没确认之前，跑动不会写入画像。";
  $("trackNote").textContent = ($("trackNote").textContent + " " + confirmed).trim();
}

function renderEvents() {
  const events = (state.events || []).slice().sort((a, b) => a.time_s - b.time_s);
  if (!events.length) {
    $("eventList").innerHTML = "<p class=\"meta\">还没有击球记录。不记录就不会出现击球统计。</p>";
    return;
  }
  $("eventList").innerHTML = events.map((event) => {
    const landing = event.landing ? `落点 ${event.landing.x}, ${event.landing.y} 米` : "落点未知";
    const mark = event.rally_mark ? `，回合${event.rally_mark}` : "";
    const rally = event.rally_id ? `，回合 ${esc(event.rally_id)}` : "";
    return `<div class="event">
      <span class="badge ${event.confirmed ? "ok" : "no"}">${event.confirmed ? "已确认" : "未确认"}</span>
      ${event.time_s} 秒 ${esc(event.stroke)}${rally}${mark}，${landing}
      ${event.note ? `<div class="meta">${esc(event.note)}</div>` : ""}
      <div class="row">
        <button type="button" data-jump="${event.time_s}">回看</button>
        <button type="button" class="ghost" data-edit="${event.id}">编辑</button>
        <button type="button" class="ghost" data-confirm="${event.id}" data-value="${event.confirmed ? "0" : "1"}">${event.confirmed ? "改回未确认" : "确认这条"}</button>
        <button type="button" class="ghost" data-del="${event.id}">删除</button>
      </div>
    </div>`;
  }).join("");
}

async function loadReports() {
  try {
    const profile = await api("/api/analysis");
    const box = $("analysis");
    if (!profile.generated) {
      box.textContent = "没有生成球员画像。\n" + profile.reason;
    } else {
      box.textContent = profile.paragraphs.join("\n\n");
    }
    const preview = await api("/api/preview");
    const previewBox = $("preview");
    if (!state.player.confirmed && preview.available && (state.player.track_ids.length || state.player.manual_points.length)) {
      previewBox.hidden = false;
      previewBox.textContent = preview.preview_message + "\n\n" + (preview.paragraphs || []).join("\n\n");
    } else {
      previewBox.hidden = true;
      previewBox.textContent = "";
    }
  } catch (err) {
    $("analysis").textContent = err.message;
  }
}

function framePoint(event) {
  const img = $("frame");
  if (!videoOf() || !img.naturalWidth) return null;
  const rect = img.getBoundingClientRect();
  const scale = Math.min(rect.width / img.naturalWidth, rect.height / img.naturalHeight);
  const offsetX = (rect.width - img.naturalWidth * scale) / 2;
  const offsetY = (rect.height - img.naturalHeight * scale) / 2;
  const x = (event.clientX - rect.left - offsetX) / scale;
  const y = (event.clientY - rect.top - offsetY) / scale;
  if (x < 0 || y < 0 || x > img.naturalWidth || y > img.naturalHeight) return null;
  return { x, y };
}

function boxesNow() {
  if (!state) return [];
  const out = [];
  for (const track of state.tracking.tracks || []) {
    let best = null;
    for (const sample of track.samples || []) {
      const distance = Math.abs(sample.t - currentTime);
      if (distance <= 0.2 && (!best || distance < best.distance)) best = { distance, sample };
    }
    if (best) out.push({ track, sample: best.sample });
  }
  return out;
}

function draw() {
  const canvas = $("overlay");
  const stage = $("stage");
  canvas.width = stage.clientWidth;
  canvas.height = stage.clientHeight;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const img = $("frame");
  if (!videoOf() || !img.naturalWidth) return;
  const stageRect = stage.getBoundingClientRect();
  const imgRect = img.getBoundingClientRect();
  const scale = Math.min(imgRect.width / img.naturalWidth, imgRect.height / img.naturalHeight);
  const originX = (imgRect.left - stageRect.left) + (imgRect.width - img.naturalWidth * scale) / 2;
  const originY = (imgRect.top - stageRect.top) + (imgRect.height - img.naturalHeight * scale) / 2;
  const X = (x) => originX + x * scale;
  const Y = (y) => originY + y * scale;
  const points = (state.calibration && state.calibration.points && state.calibration.points.length)
    ? state.calibration.points : (state.calibration_draft || []);
  if (points.length) {
    ctx.strokeStyle = "#f2d15a";
    ctx.lineWidth = 2;
    ctx.beginPath();
    points.forEach((point, index) => {
      const x = X(point[0]);
      const y = Y(point[1]);
      if (index === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    if (points.length === 4) ctx.closePath();
    ctx.stroke();
    points.forEach((point, index) => {
      ctx.fillStyle = "#8f1d1d";
      ctx.beginPath();
      ctx.arc(X(point[0]), Y(point[1]), 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#1c1915";
      ctx.font = "14px sans-serif";
      ctx.fillText(String(index + 1), X(point[0]) + 6, Y(point[1]) - 6);
    });
  }
  const chosen = new Set(state.player.track_ids || []);
  for (const item of boxesNow()) {
    const box = item.sample.box;
    if (!box) continue;
    ctx.strokeStyle = chosen.has(item.track.id) ? "#0f6e56" : "#1c1915";
    ctx.lineWidth = chosen.has(item.track.id) ? 3 : 2;
    ctx.strokeRect(X(box[0]), Y(box[1]), X(box[2]) - X(box[0]), Y(box[3]) - Y(box[1]));
    ctx.fillStyle = ctx.strokeStyle;
    ctx.font = "14px sans-serif";
    const flag = item.sample.low_conf ? " 低置信" : "";
    ctx.fillText("#" + item.track.id + flag, X(box[0]), Y(box[1]) - 4);
  }
  for (const point of state.player.manual_points || []) {
    if (Math.abs(point.t - currentTime) > 0.25) continue;
    ctx.fillStyle = "#0f6e56";
    ctx.beginPath();
    ctx.arc(X(point.x), Y(point.y), 5, 0, Math.PI * 2);
    ctx.fill();
  }
}

async function seek(time) {
  const video = videoOf();
  if (!video) return;
  currentTime = Math.max(0, Math.min(video.duration_s, Number(time) || 0));
  $("time").value = currentTime.toFixed(2);
  $("slider").value = String(video.duration_s ? Math.round(currentTime / video.duration_s * 1000) : 0);
  $("timeLabel").textContent = clock(currentTime) + " / " + clock(video.duration_s);
  const token = ++frameToken;
  const response = await fetch("/api/frame?t=" + encodeURIComponent(currentTime));
  if (!response.ok || token !== frameToken) {
    if (!response.ok) {
      let message = "这一帧读不出来。";
      try { message = (await response.json()).error || message; } catch (err) { /* 保持上面的话 */ }
      say(message, true);
    }
    return;
  }
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  const img = $("frame");
  const previous = img.dataset.url;
  img.onload = () => {
    if (previous) URL.revokeObjectURL(previous);
    draw();
  };
  img.src = url;
  img.dataset.url = url;
}

function stop() {
  playing = false;
  $("play").textContent = "播放";
  if (playTimer) clearInterval(playTimer);
  playTimer = null;
}

function step(direction) {
  const video = videoOf();
  if (!video) return;
  const dt = 1 / video.fps;
  seek(currentTime + direction * dt);
}

async function act(work) {
  try {
    say("");
    await work();
  } catch (err) {
    say(err.message, true);
  }
}

function setMode(next) {
  mode = next;
  $("footMode").classList.toggle("mode-on", mode === "foot");
  $("landingMode").classList.toggle("mode-on", mode === "landing");
  renderCalibration();
}

function showLanding() {
  $("landingText").textContent = landing
    ? `落点：场地坐标 ${landing.x} 米，${landing.y} 米（人工标注）`
    : "落点：未知";
  const dot = $("landingDot");
  if (!landing) {
    dot.setAttribute("cx", "-10");
    return;
  }
  dot.setAttribute("cx", String(landing.x * 10));
  dot.setAttribute("cy", String((23.77 - landing.y) * 10));
}

function eventPayload() {
  return {
    time_s: $("evTime").value,
    stroke: $("evStroke").value,
    rally_id: $("evRally").value,
    rally_mark: $("evMark").value,
    note: $("evNote").value,
    landing: landing,
    confirmed: false,
    player_label: $("label").value,
  };
}

$("stage").addEventListener("click", (event) => act(async () => {
  const point = framePoint(event);
  if (!point) return;
  if (mode === "foot") {
    state = await api("/api/player/manual", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ t: currentTime, x: point.x, y: point.y }),
    });
    render();
    return;
  }
  if (mode === "landing") {
    const mapped = await api("/api/project", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(point),
    });
    landing = { x: mapped.x, y: mapped.y };
    if (mapped.warning) say(mapped.warning);
    showLanding();
    return;
  }
  if (mode === "select") {
    const hit = boxesNow().find((item) => {
      const box = item.sample.box;
      return box && point.x >= box[0] && point.x <= box[2] && point.y >= box[1] && point.y <= box[3];
    });
    if (!hit) {
      say("这个位置没有编号。可以先检测，或改用右侧列表。");
      return;
    }
    const ids = new Set(state.player.track_ids || []);
    if (ids.has(hit.track.id)) ids.delete(hit.track.id); else ids.add(hit.track.id);
    state = await api("/api/player", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ track_ids: Array.from(ids), label: $("label").value }),
    });
    render();
    return;
  }
  state = await api("/api/calibration/point", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(point),
  });
  render();
}));

$("file").addEventListener("change", () => act(async () => {
  const file = $("file").files[0];
  if (!file) throw new Error("没有选择文件。");
  if (file.size === 0) throw new Error("这个文件是空的，没有画面。");
  say("正在把视频复制到本机 output 文件夹，请稍等。");
  state = await api("/api/video?name=" + encodeURIComponent(file.name), { method: "POST", body: file });
  $("file").value = "";
  say("视频已导入。之前的标定和记录已清空。");
  render();
}));

$("openPath").addEventListener("click", () => act(async () => {
  state = await api("/api/video/path", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path: $("path").value }),
  });
  say("视频已导入。之前的标定和记录已清空。");
  render();
}));

$("relink").addEventListener("click", () => act(async () => {
  state = await api("/api/video/relink", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path: $("relinkPath").value }),
  });
  say("已重新连上原来的视频。");
  render();
}));

$("reset").addEventListener("click", () => act(async () => {
  state = await api("/api/reset", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
  landing = null;
  editingId = null;
  showLanding();
  say("已回到空白。没有保留上一份数据。");
  render();
}));

$("undoPoint").addEventListener("click", () => act(async () => { state = await api("/api/calibration/undo", { method: "POST", body: "{}" }); render(); }));
$("clearCalib").addEventListener("click", () => act(async () => { state = await api("/api/calibration/clear", { method: "POST", body: "{}" }); render(); }));
$("confirmCalib").addEventListener("click", () => act(async () => {
  state = await api("/api/calibration/confirm", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ override_warning: $("override").checked }),
  });
  say("标定已确认。");
  render();
}));

$("track").addEventListener("click", () => act(async () => {
  await api("/api/track/start", { method: "POST", body: "{}" });
  setMode("select");
  const timer = setInterval(async () => {
    try {
      const status = await api("/api/track/status");
      $("progressWrap").hidden = false;
      $("progress").innerHTML = `<span style="width:${Math.round((status.progress || 0) * 100)}%"></span>`;
      $("progressText").textContent = status.message || "";
      if (status.status !== "running") {
        clearInterval(timer);
        await refresh();
      }
    } catch (err) {
      clearInterval(timer);
      say(err.message, true);
    }
  }, 600);
}));

$("confirmPlayer").addEventListener("click", () => act(async () => {
  state = await api("/api/player", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ track_ids: state.player.track_ids, label: $("label").value }),
  });
  state = await api("/api/player/confirm", { method: "POST", body: "{}" });
  say("已确认指定球员。这不是身份识别。");
  render();
}));
$("clearPlayer").addEventListener("click", () => act(async () => {
  state = await api("/api/player/clear", { method: "POST", body: "{}" });
  say("已清除球员指定。击球记录还在。");
  render();
}));
$("label").addEventListener("change", () => act(async () => {
  state = await api("/api/player", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ track_ids: state.player.track_ids, label: $("label").value }),
  });
}));

$("exclude").addEventListener("click", () => act(async () => {
  state = await api("/api/player/exclusion", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ t0: $("ex0").value, t1: $("ex1").value, note: "不是要看的这段" }),
  });
  render();
}));
$("footMode").addEventListener("click", () => setMode(mode === "foot" ? "calib" : "foot"));
$("landingMode").addEventListener("click", () => setMode(mode === "landing" ? "calib" : "landing"));
$("landingUnknown").addEventListener("click", () => { landing = null; showLanding(); });

$("minimap").addEventListener("click", (event) => {
  const rect = $("minimap").getBoundingClientRect();
  const x = (event.clientX - rect.left) / rect.width * 8.23;
  const y = (1 - (event.clientY - rect.top) / rect.height) * 23.77;
  landing = { x: Math.round(x * 1000) / 1000, y: Math.round(y * 1000) / 1000 };
  showLanding();
});

$("useNow").addEventListener("click", () => { $("evTime").value = currentTime.toFixed(2); });
$("cancelEdit").addEventListener("click", () => {
  editingId = null;
  $("cancelEdit").hidden = true;
  $("saveEvent").textContent = "添加为未确认";
});
$("saveEvent").addEventListener("click", () => act(async () => {
  const payload = eventPayload();
  if (editingId) {
    const existing = (state.events || []).find((item) => item.id === editingId);
    payload.confirmed = existing ? existing.confirmed : false;
    state = await api("/api/events/" + encodeURIComponent(editingId), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    editingId = null;
    $("cancelEdit").hidden = true;
    $("saveEvent").textContent = "添加为未确认";
    say("击球记录已修改。");
  } else {
    state = await api("/api/events", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    say("已添加一条未确认击球。确认后才会进入统计。");
  }
  landing = null;
  showLanding();
  render();
}));

$("play").addEventListener("click", () => {
  if (!videoOf()) { say("请先导入视频。", true); return; }
  if (playing) { stop(); return; }
  playing = true;
  $("play").textContent = "暂停";
  playTimer = setInterval(() => {
    const video = videoOf();
    if (!video || currentTime >= video.duration_s) { stop(); return; }
    seek(Math.min(video.duration_s, currentTime + 0.2));
  }, 220);
});
$("prev").addEventListener("click", () => step(-1));
$("next").addEventListener("click", () => step(1));
$("slider").addEventListener("input", () => {
  const video = videoOf();
  if (!video) return;
  seek(Number($("slider").value) / 1000 * video.duration_s);
});
$("time").addEventListener("change", () => seek($("time").value));

$("trackList").addEventListener("click", (event) => act(async () => {
  const button = event.target.closest("button");
  if (!button) return;
  if (button.dataset.jump) { seek(button.dataset.jump); return; }
  if (!button.dataset.track) return;
  const id = Number(button.dataset.track);
  const ids = new Set(state.player.track_ids || []);
  if (ids.has(id)) ids.delete(id); else ids.add(id);
  state = await api("/api/player", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ track_ids: Array.from(ids), label: $("label").value }),
  });
  setMode("select");
  render();
}));
$("exclusionList").addEventListener("click", (event) => act(async () => {
  const button = event.target.closest("button");
  if (!button || button.dataset.ex == null) return;
  state = await api("/api/player/exclusion?index=" + button.dataset.ex, { method: "DELETE" });
  render();
}));
$("manualList").addEventListener("click", (event) => act(async () => {
  const button = event.target.closest("button");
  if (!button) return;
  if (button.dataset.jump) { seek(button.dataset.jump); return; }
  if (button.dataset.manual == null) return;
  state = await api("/api/player/manual?index=" + button.dataset.manual, { method: "DELETE" });
  render();
}));
$("eventList").addEventListener("click", (event) => act(async () => {
  const button = event.target.closest("button");
  if (!button) return;
  if (button.dataset.jump) { seek(button.dataset.jump); return; }
  if (button.dataset.del) {
    state = await api("/api/events/" + encodeURIComponent(button.dataset.del), { method: "DELETE" });
    say("已删除这条击球记录。");
    render();
    return;
  }
  if (button.dataset.confirm) {
    state = await api("/api/events/" + encodeURIComponent(button.dataset.confirm) + "/confirm", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ confirmed: button.dataset.value === "1" }),
    });
    render();
    return;
  }
  if (button.dataset.edit) {
    const item = (state.events || []).find((eventItem) => eventItem.id === button.dataset.edit);
    if (!item) return;
    editingId = item.id;
    $("evTime").value = item.time_s;
    $("evStroke").value = item.stroke;
    $("evRally").value = item.rally_id || "";
    $("evMark").value = item.rally_mark || "";
    $("evNote").value = item.note || "";
    landing = item.landing ? { x: item.landing.x, y: item.landing.y } : null;
    showLanding();
    $("saveEvent").textContent = "保存修改";
    $("cancelEdit").hidden = false;
    seek(item.time_s);
  }
}));

$("refreshAnalysis").addEventListener("click", () => loadReports());
$("exportSave").addEventListener("click", () => act(async () => {
  const result = await api("/api/export/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ directory: $("exportDir").value }),
  });
  $("exportResult").textContent = "已保存到 " + result.directory;
}));
$("saveSession").addEventListener("click", () => act(async () => {
  const result = await api("/api/session/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path: $("sessionPath").value }),
  });
  $("sessionResult").textContent = result.message + " 路径：" + result.path;
  $("sessionPath").value = result.path;
}));
$("loadSession").addEventListener("click", () => act(async () => {
  state = await api("/api/session/load", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path: $("sessionPath").value }),
  });
  say("会话已打开。");
  render();
}));
$("sessionFile").addEventListener("change", () => act(async () => {
  const file = $("sessionFile").files[0];
  if (!file) throw new Error("没有选择会话文件。");
  const text = await file.text();
  state = await api("/api/session/upload", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: text,
  });
  $("sessionFile").value = "";
  say("会话已打开。");
  render();
}));
$("synthetic").addEventListener("click", () => act(async () => {
  if (!window.confirm("要打开合成示例吗？当前画面上的内容会被换掉。这不是真实比赛，也不能说明准确率。")) return;
  say("正在生成合成示例…");
  state = await api("/api/synthetic", { method: "POST", body: "{}" });
  say("已打开合成示例。请看红色提示，不要把它当成真实分析结果。");
  render();
}));

document.addEventListener("keydown", (event) => {
  if (event.target.matches("input, textarea, select")) return;
  if (event.key === "ArrowLeft") step(-1);
  if (event.key === "ArrowRight") step(1);
});
window.addEventListener("resize", draw);

refresh().catch((err) => say(err.message, true));
