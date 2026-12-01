"use strict";

const $ = (id) => document.getElementById(id);
const canvas = $("canvas");
const stage = $("stage");
const ctx = canvas.getContext("2d");
const labels = {crack: "有裂缝", no_crack: "无裂缝", uncertain: "待复核"};
const palette = {crack: "#ff6b67", joint: "#45d4d0", uncertain: "#ffc65d"};
const empty = () => ({label: null, done: false, strokes: [], notes: "", revision: 0});

let photos = [];
let records = {};
let current = null;
let image = null;
let tool = "crack";
let pointer = null;
let space = false;
let view = {scale: 1, fit: 1, x: 0, y: 0};
let dirty = false;
let busy = false;
let draftTimer;
let saving = Promise.resolve(true);

const currentRecord = () => current && (records[current.id] ??= empty());
const selected = (button, yes) => {
  button.classList.toggle("active", yes);
  button.setAttribute("aria-pressed", String(yes));
};

function feedback(text = "", type = "") {
  const element = $("message");
  element.textContent = text;
  element.className = type;
}

function saveState(text, kind = "") {
  const element = $("save-state");
  element.textContent = text;
  element.dataset.state = kind;
}

function visiblePhotos() {
  const filter = $("filter").value;
  if (filter === "all") return photos;
  return photos.filter((photo) => Boolean(records[photo.id]?.done) === (filter === "reviewed"));
}

function queueText(className, content) {
  const span = document.createElement("span");
  span.className = className;
  span.textContent = content;
  return span;
}

function renderQueue() {
  const done = photos.filter(({id}) => records[id]?.done).length;
  $("progress").textContent = done + " / " + photos.length + " 已完成";
  const buttons = visiblePhotos().map((photo) => {
    const button = document.createElement("button");
    const record = records[photo.id];
    const status = record?.done ? labels[record.label] : record?.revision ? "草稿" : "未标注";
    button.type = "button";
    button.classList.toggle("active", current?.id === photo.id);
    if (record?.done) button.dataset.state = "reviewed";
    if (current?.id === photo.id) button.setAttribute("aria-current", "true");
    button.append(queueText("queue-number", String(photo.id).padStart(2, "0")));
    const copy = queueText("queue-copy", "");
    copy.append(queueText("queue-title", photo.id + "_Color.png"));
    copy.append(queueText("queue-meta", "初始标签 · " + labels[photo.folder_hint]));
    button.append(copy, queueText("queue-state", status));
    button.addEventListener("click", () => navigate(photo));
    return button;
  });
  if (!buttons.length) buttons.push(queueText("queue-empty", "这个类别暂无照片"));
  $("queue").replaceChildren(...buttons);
}

function updateControls() {
  const record = currentRecord();
  $("photo-title").textContent = current ? current.id + "_Color.png" : "读取照片";
  $("label-hint").textContent = current ? "采集时暂定：" + labels[current.folder_hint] + " · 请按照片判断" : "";
  $("status-text").textContent = record?.done ? "已完成 · " + labels[record.label] : "待标注";
  $("mark-count").textContent = (record?.strokes.length ?? 0) + " 条笔迹";
  for (const key of Object.keys(labels)) selected($("label-" + key), record?.label === key);
  for (const key of [...Object.keys(palette), "pan"]) selected($("tool-" + key), tool === key);
  $("undo").disabled = !(record?.strokes.length);
  $("clear").disabled = !(record?.strokes.length);
  $("save").disabled = !current || busy;
  const ordered = visiblePhotos();
  const index = ordered.findIndex((photo) => photo.id === current?.id);
  $("previous").disabled = index <= 0 || busy;
  $("next").disabled = (!ordered.length || index === ordered.length - 1) || busy;
  canvas.style.cursor = pointer?.mode === "pan" ? "grabbing" : tool === "pan" || space ? "grab" : "crosshair";
}

function resizeCanvas() {
  const size = stage.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(size.width * dpr));
  canvas.height = Math.max(1, Math.round(size.height * dpr));
  fitImage();
}

function fitImage() {
  if (!image) {
    draw();
    return;
  }
  const bounds = canvas.getBoundingClientRect();
  const scale = Math.max(0.02, Math.min((bounds.width - 16) / image.width, (bounds.height - 16) / image.height));
  view = {scale, fit: scale, x: (bounds.width - image.width * scale) / 2,
          y: (bounds.height - image.height * scale) / 2};
  draw();
}

function drawStroke(stroke) {
  if (stroke.points.length === 0) return;
  ctx.strokeStyle = palette[stroke.kind];
  ctx.fillStyle = ctx.strokeStyle;
  ctx.globalAlpha = 0.85;
  ctx.lineWidth = stroke.width;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  const [x, y] = stroke.points[0];
  ctx.beginPath();
  if (stroke.points.length === 1) {
    ctx.arc(x, y, stroke.width / 2, 0, 2 * Math.PI);
    ctx.fill();
    return;
  }
  ctx.moveTo(x, y);
  for (const [nextX, nextY] of stroke.points.slice(1)) ctx.lineTo(nextX, nextY);
  ctx.stroke();
}

function draw() {
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!image) return;
  const dpr = window.devicePixelRatio || 1;
  ctx.save();
  ctx.setTransform(view.scale * dpr, 0, 0, view.scale * dpr, view.x * dpr, view.y * dpr);
  ctx.drawImage(image, 0, 0);
  ctx.beginPath();
  ctx.rect(0, 0, image.width, image.height);
  ctx.clip();
  for (const stroke of currentRecord().strokes) drawStroke(stroke);
  if (pointer?.stroke) drawStroke(pointer.stroke);
  ctx.restore();
  $("zoom-text").textContent = Math.round(view.scale * 100) + "%";
}

function zoom(factor, x, y) {
  if (!image || pointer) return;
  const next = Math.min(6, Math.max(view.fit * 0.65, view.scale * factor));
  const ratio = next / view.scale;
  view.x = x - (x - view.x) * ratio;
  view.y = y - (y - view.y) * ratio;
  view.scale = next;
  draw();
}

function canvasPoint(event) {
  const box = canvas.getBoundingClientRect();
  return {x: event.clientX - box.left, y: event.clientY - box.top};
}

function photoPoint({x, y}, clamp = false) {
  const px = (x - view.x) / view.scale;
  const py = (y - view.y) / view.scale;
  if (!clamp && (px < 0 || py < 0 || px > image.width || py > image.height)) return null;
  return [Math.round(Math.min(image.width, Math.max(0, px)) * 10) / 10,
          Math.round(Math.min(image.height, Math.max(0, py)) * 10) / 10];
}

function changed(resetDone = true) {
  if (resetDone) currentRecord().done = false;
  dirty = true;
  saveState("有待保存的更改", "pending");
  updateControls();
  clearTimeout(draftTimer);
  draftTimer = setTimeout(() => flush(), 350);
}

function flush() {
  clearTimeout(draftTimer);
  saving = saving.then(async () => {
    if (!current || !dirty) return true;
    const id = current.id;
    const record = currentRecord();
    const snapshot = JSON.stringify(record);
    saveState("正在保存", "pending");
    try {
      const response = await fetch("/api/annotation/" + id, {
        method: "PUT", headers: {"Content-Type": "application/json"}, body: snapshot,
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error || "保存失败");
      const editedDuringSave = JSON.stringify(record) !== snapshot;
      record.revision = payload.revision;
      dirty = editedDuringSave;
      saveState(dirty ? "有待保存的更改" : "已保存到本机", dirty ? "pending" : "saved");
      renderQueue();
      updateControls();
      return true;
    } catch (error) {
      saveState("保存失败", "error");
      feedback(error.message + "。请保持本页打开后重试。", "error");
      return false;
    }
  });
  return saving;
}

async function drain() {
  while (dirty) {
    if (!await flush()) return false;
  }
  return true;
}

function loadPhoto(photo) {
  current = photo;
  image = null;
  pointer = null;
  $("notes").value = currentRecord().notes;
  feedback();
  renderQueue();
  updateControls();
  draw();
  const incoming = new Image();
  incoming.onload = () => {
    if (current?.id !== photo.id) return;
    image = incoming;
    fitImage();
  };
  incoming.onerror = () => {
    if (current?.id === photo.id) feedback("无法载入原图，请重新打开这张照片。", "error");
  };
  incoming.src = "/api/photo/" + photo.id;
}

async function navigate(photo) {
  if (!photo || current?.id === photo.id || busy || pointer) return;
  busy = true;
  updateControls();
  if (await drain()) loadPhoto(photo);
  busy = false;
  updateControls();
}

function move(direction) {
  const ordered = visiblePhotos();
  const index = ordered.findIndex(({id}) => id === current?.id);
  navigate(ordered[index + direction]);
}

function addStroke(stroke) {
  const record = currentRecord();
  if (record.strokes.length >= 250) {
    feedback("每张图最多 250 条笔迹。", "error");
    return;
  }
  record.strokes.push(stroke);
  feedback();
  changed();
}

function finishPointer(event, keep) {
  if (!pointer || pointer.id !== event.pointerId) return;
  const stroke = pointer.stroke;
  pointer = null;
  if (keep && stroke) addStroke(stroke);
  if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
  updateControls();
  draw();
}

canvas.addEventListener("pointerdown", (event) => {
  if (!image || pointer || busy || ![0, 1].includes(event.button)) return;
  const position = canvasPoint(event);
  if (tool === "pan" || space || event.button === 1) {
    pointer = {id: event.pointerId, mode: "pan", start: position, viewX: view.x, viewY: view.y};
  } else {
    const point = photoPoint(position);
    if (!point) return;
    pointer = {id: event.pointerId, mode: "draw", stroke: {
      kind: tool, width: Number($("width").value), points: [point],
    }};
  }
  event.preventDefault();
  canvas.setPointerCapture(event.pointerId);
  updateControls();
  draw();
});

canvas.addEventListener("pointermove", (event) => {
  if (!pointer || pointer.id !== event.pointerId) return;
  const position = canvasPoint(event);
  if (pointer.mode === "pan") {
    view.x = pointer.viewX + position.x - pointer.start.x;
    view.y = pointer.viewY + position.y - pointer.start.y;
  } else {
    const points = pointer.stroke.points;
    const point = photoPoint(position, true);
    const last = points[points.length - 1];
    if (points.length < 5000 && Math.hypot(point[0] - last[0], point[1] - last[1]) >= 0.7) {
      points.push(point);
    }
  }
  draw();
});
canvas.addEventListener("pointerup", (event) => finishPointer(event, true));
canvas.addEventListener("pointercancel", (event) => finishPointer(event, false));
canvas.addEventListener("wheel", (event) => {
  event.preventDefault();
  const {x, y} = canvasPoint(event);
  zoom(event.deltaY < 0 ? 1.15 : 1 / 1.15, x, y);
}, {passive: false});

function undo() {
  if (busy || !currentRecord()?.strokes.length) return;
  currentRecord().strokes.pop();
  changed();
  draw();
}

for (const label of Object.keys(labels)) $("label-" + label).addEventListener("click", () => {
  if (!current || busy || currentRecord().label === label) return;
  currentRecord().label = label;
  feedback();
  changed();
});

for (const key of [...Object.keys(palette), "pan"]) $("tool-" + key).addEventListener("click", () => {
  tool = key;
  updateControls();
});

$("width").addEventListener("input", () => { $("width-text").textContent = $("width").value + " px"; });
$("notes").maxLength = 1000;
$("notes").addEventListener("input", () => {
  if (!current) return;
  currentRecord().notes = $("notes").value;
  changed(false);
});
$("undo").addEventListener("click", undo);
$("clear").addEventListener("click", () => {
  if (busy || !currentRecord()?.strokes.length || !window.confirm("清除当前照片上的全部笔迹？")) return;
  currentRecord().strokes = [];
  changed();
  draw();
});
$("fit").addEventListener("click", fitImage);
$("zoom-in").addEventListener("click", () => zoom(1.25, stage.clientWidth / 2, stage.clientHeight / 2));
$("zoom-out").addEventListener("click", () => zoom(0.8, stage.clientWidth / 2, stage.clientHeight / 2));
$("previous").addEventListener("click", () => move(-1));
$("next").addEventListener("click", () => move(1));
$("filter").addEventListener("change", () => { renderQueue(); updateControls(); });

async function saveAndNext() {
  if (!current || busy || pointer) return;
  const record = currentRecord();
  if (!record.label) {
    feedback("请先选择整张照片的结论。", "error");
    return;
  }
  const crack = record.strokes.some(({kind}) => kind === "crack");
  if (record.label === "crack" && !crack) {
    feedback("请用红色画笔描出至少一段真实裂缝。", "error");
    return;
  }
  if (record.label === "no_crack" && crack) {
    feedback("「无裂缝」与红色裂缝笔迹冲突，请检查。", "error");
    return;
  }
  const ordered = visiblePhotos();
  const index = ordered.findIndex(({id}) => id === current.id);
  const nextPhoto = ordered[index + 1] || ordered.find(({id}) => id !== current.id && !records[id]?.done);
  record.done = true;
  dirty = true;
  busy = true;
  updateControls();
  const ok = await drain();
  busy = false;
  if (ok) {
    feedback("已保存这张照片。", "success");
    if (nextPhoto) loadPhoto(nextPhoto);
  }
  updateControls();
}

$("save").addEventListener("click", saveAndNext);
$("export").addEventListener("click", async () => {
  if (await drain()) {
    const link = document.createElement("a");
    link.href = "/api/export";
    link.download = "gemini335_annotations.json";
    link.click();
  }
});

window.addEventListener("keydown", (event) => {
  if (event.ctrlKey && event.key === "Enter") {
    event.preventDefault();
    saveAndNext();
    return;
  }
  if (event.target.closest?.("input, textarea, select, button, [contenteditable]")) return;
  if (event.code === "Space") {
    event.preventDefault();
    space = true;
    updateControls();
  }
  if (event.ctrlKey && event.key.toLowerCase() === "z") {
    event.preventDefault();
    undo();
  }
  if (event.key === "ArrowLeft") move(-1);
  if (event.key === "ArrowRight") move(1);
});
window.addEventListener("keyup", (event) => {
  if (event.code === "Space") { space = false; updateControls(); }
});
window.addEventListener("blur", () => { space = false; updateControls(); });
window.addEventListener("beforeunload", (event) => {
  if (dirty || pointer?.stroke) { event.preventDefault(); event.returnValue = ""; }
});
new ResizeObserver(resizeCanvas).observe(stage);

async function start() {
  try {
    const response = await fetch("/api/workspace");
    if (!response.ok) throw new Error("无法连接本机标注程序");
    const workspace = await response.json();
    records = workspace.records;
    $("dataset-name").textContent = workspace.dataset;
    photos = workspace.photos.sort((a, b) => a.id - b.id);
    saveState("本机保存", "saved");
    loadPhoto(photos.find(({id}) => !records[id]?.done) || photos[0]);
  } catch (error) {
    feedback(error.message, "error");
    saveState("加载失败", "error");
  }
}
start();
