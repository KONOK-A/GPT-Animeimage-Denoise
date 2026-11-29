'use strict';

function editedRuns(current, base) {
  const runs = [];
  for (let i = 0; i < current.length;) {
    if (current[i] === base[i]) {
      i++;
      continue;
    }
    const start = i;
    const value = current[i++];
    while (i < current.length && current[i] === value && current[i] !== base[i]) i++;
    runs.push([start, i - start, value]);
  }
  return runs;
}

function validateRuns(runs, length, values) {
  if (!Array.isArray(runs)) throw new Error('草稿的像素修改格式错误。');
  let after = 0;
  for (const run of runs) {
    if (!Array.isArray(run) || run.length !== 3 || !run.every(Number.isInteger)) {
      throw new Error('草稿的像素修改格式错误。');
    }
    const [start, count, value] = run;
    if (start < after || count < 1 || start + count > length || !values.has(value)) {
      throw new Error('草稿含越界或重复的像素修改。');
    }
    after = start + count;
  }
}

function fillRuns(array, runs) {
  for (const [start, count, value] of runs) array.fill(value, start, start + count);
}

async function decode(data) {
  const bytes = Uint8Array.from(atob(data), letter => letter.charCodeAt(0));
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

function startReview(data) {
  const lookup = id => document.getElementById(id);
  const message = lookup('message');
  const status = (text, error = false) => {
    message.textContent = text;
    message.classList.toggle('error', error);
  };

  if (!data) {
    status('找不到裁片数据。请在完整审阅包内打开 index.html。', true);
    return;
  }
  if (typeof DecompressionStream !== 'function') {
    status('浏览器无法读取裁片遮罩，请使用当前版本的 Edge、Chrome 或 Firefox。', true);
    return;
  }

  const {regions, manifest_sha256: manifestHash, colors} = data;
  const storeKey = `gaid-roi-review:${manifestHash}`;
  const canvas = lookup('paint');
  const ctx = canvas.getContext('2d');
  const views = lookup('views');
  const labels = ['背景', '皮肤', '脸', '头发', '眼睛', '嘴', '服饰', '外物'];
  const choices = [
    ...labels.map((name, value) => ({name, value, color: colors[value]})),
    {name: '忽略', value: 255},
    {name: '保留原图', value: 255, color: [128, 255, 205], keep: true},
    {name: '擦除保线', value: 0, color: [50, 69, 84], keep: true},
  ];

  let records = new Map();
  let current = 0;
  let sequence = 0;
  let active = null;
  let brush = null;
  let stroke = null;
  let renderFrame = 0;
  let loadFailed = false;
  const buttons = [];

  const record = id => records.get(id) || {labels: [], keep: [], confirmed: false};
  const dimensions = roi => [roi.xyxy[2] - roi.xyxy[0], roi.xyxy[3] - roi.xyxy[1]];

  function extractRecords(draft) {
    if (draft?.schema_version !== 1 || draft.manifest_sha256 !== manifestHash ||
        !draft.regions || typeof draft.regions !== 'object' || Array.isArray(draft.regions)) {
      throw new Error('该文件属于其他审阅包，或文件格式不正确。');
    }
    const supplied = Object.entries(draft.regions);
    const fromFile = new Map(supplied);
    const result = new Map();
    for (const roi of regions) {
      if (!fromFile.has(roi.id)) continue;
      const state = fromFile.get(roi.id);
      if (typeof state?.confirmed !== 'boolean') throw new Error('草稿缺少有效的确认状态。');
      const [width, height] = dimensions(roi);
      validateRuns(state.labels, width * height, new Set([0, 1, 2, 3, 4, 5, 6, 7, 255]));
      validateRuns(state.keep, width * height, new Set([0, 255]));
      result.set(roi.id, state);
    }
    if (result.size !== supplied.length) throw new Error('草稿含当前审阅包中不存在的裁片。');
    return result;
  }

  function snapshot(approved) {
    return {schema_version: 1, approved, manifest_sha256: manifestHash, regions: Object.fromEntries(records)};
  }

  function saveLocal() {
    try {
      localStorage.setItem(storeKey, JSON.stringify(snapshot(false)));
      return true;
    } catch {
      return false;
    }
  }

  function persist() {
    if (!saveLocal()) status('浏览器暂时无法自动保存，请点「保存草稿」。', true);
  }

  function download(approved) {
    const blob = new Blob([JSON.stringify(snapshot(approved), null, 2)], {type: 'application/json'});
    const anchor = document.createElement('a');
    anchor.download = approved ? 'review-approval.json' : 'review-draft.json';
    anchor.href = URL.createObjectURL(blob);
    document.body.append(anchor);
    anchor.click();
    anchor.remove();
    const url = anchor.href;
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    status(approved ? '已导出 review-approval.json。把这个文件交回验收即可。' : '已导出 review-draft.json。');
  }

  function syncControls() {
    let completed = 0;
    for (const [i, button] of buttons.entries()) {
      const isDone = record(regions[i].id).confirmed;
      if (isDone) completed++;
      button.querySelector('.done-mark').textContent = isDone ? '✓' : '○';
      button.setAttribute('aria-label', `${regions[i].title}${isDone ? '，已确认' : '，待确认'}`);
      button.setAttribute('aria-current', i === current ? 'true' : 'false');
    }
    const currentRecord = record(regions[current].id);
    lookup('progress').max = regions.length;
    lookup('progress').value = completed;
    lookup('progress-text').textContent = `已确认 ${completed} / ${regions.length}`;
    lookup('finalize').disabled = completed !== regions.length;
    lookup('previous').disabled = current === 0;
    lookup('next').disabled = current === regions.length - 1;
    lookup('confirm').disabled = !active;
    lookup('confirm').textContent = currentRecord.confirmed ? '取消此裁片确认' : '确认此裁片并继续';
    lookup('undo').disabled = !active?.history.length;
    const edited = currentRecord.labels.length > 0 || currentRecord.keep.length > 0;
    lookup('reset').disabled = !active || !edited;
    lookup('overlay-title').textContent = currentRecord.confirmed ? '已确认标注'
      : edited ? '你的标注草稿 · 待核对' : '旧版分区预标注 · 待核对';
  }

  function fit() {
    const [width, height] = dimensions(regions[current]);
    const zoom = lookup('zoom').value;
    const scale = zoom === 'fit' ? Math.max(.01, Math.min((views.clientWidth - 33) / 2 / width,
      Math.max(220, window.innerHeight * .56) / height, 2.5)) : Number(zoom);
    views.style.setProperty('--crop-width', `${Math.round(width * scale)}px`);
    views.style.setProperty('--crop-height', `${Math.round(height * scale)}px`);
  }

  function draw() {
    renderFrame = 0;
    if (!active) return;
    const {labels: pixels, keep, layer} = active;
    const opacity = Math.round(Number(lookup('opacity').value) * 2.55);
    const showKeep = lookup('show-keep').checked;
    for (let i = 0; i < pixels.length; i++) {
      const label = pixels[i];
      const j = i * 4;
      const x = i % canvas.width;
      const y = Math.floor(i / canvas.width);
      const stripe = (x + y) % 14 < 7 ? 252 : 29;
      const preserve = showKeep && keep[i] === 255;
      layer.data[j] = preserve ? 81 : label === 255 ? stripe : colors[label][0];
      layer.data[j + 1] = preserve ? 255 : label === 255 ? stripe : colors[label][1];
      layer.data[j + 2] = preserve ? 194 : label === 255 ? stripe : colors[label][2];
      layer.data[j + 3] = preserve ? 223 : opacity;
    }
    ctx.putImageData(layer, 0, 0);
  }

  function queueDraw() {
    if (!renderFrame) renderFrame = requestAnimationFrame(draw);
  }

  async function load(index) {
    finishStroke();
    current = index;
    active = null;
    if (loadFailed && message.classList.contains('error')) status('');
    loadFailed = false;
    lookup('retry').hidden = true;
    const token = ++sequence;
    const roi = regions[current];
    const [width, height] = dimensions(roi);
    const [x0, y0] = roi.xyxy;
    lookup('region-title').textContent = roi.title;
    lookup('region-note').textContent = roi.note;
    lookup('region-source').textContent = `${roi.source_file}　${width} × ${height} px　位置 ${x0}, ${y0}`;
    lookup('context-image').src = roi.context;
    const box = lookup('context-box');
    const [sourceWidth, sourceHeight] = roi.source_size;
    box.style.left = `${100 * x0 / sourceWidth}%`;
    box.style.top = `${100 * y0 / sourceHeight}%`;
    box.style.width = `${100 * width / sourceWidth}%`;
    box.style.height = `${100 * height / sourceHeight}%`;
    const originals = [lookup('original'), lookup('underlay')];
    for (const img of originals) img.src = roi.original;
    canvas.width = width;
    canvas.height = height;
    views.scrollLeft = views.scrollTop = 0;
    fit();
    syncControls();
    try {
      const [packed] = await Promise.all([decode(roi.data), ...originals.map(img => img.decode())]);
      if (token !== sequence) return;
      if (packed.length !== width * height * 2 || originals.some(img =>
          img.naturalWidth !== width || img.naturalHeight !== height)) {
        throw new Error('Unexpected crop dimensions');
      }
      const baseLabels = packed.subarray(0, width * height);
      const baseKeep = packed.subarray(width * height);
      const state = record(roi.id);
      active = {baseLabels, baseKeep, labels: baseLabels.slice(), keep: baseKeep.slice(),
        history: [], layer: ctx.createImageData(width, height)};
      fillRuns(active.labels, state.labels);
      fillRuns(active.keep, state.keep);
      queueDraw();
      syncControls();
      if (message.textContent === '正在重新载入…') status('已重新载入。');
    } catch {
      if (token === sequence) {
        loadFailed = true;
        status('原图或遮罩读取失败。检查审阅包是否完整，然后重试。', true);
        lookup('retry').hidden = false;
      }
    }
  }

  function saveEdit() {
    records.set(regions[current].id, {confirmed: false,
      labels: editedRuns(active.labels, active.baseLabels), keep: editedRuns(active.keep, active.baseKeep)});
    persist();
    syncControls();
  }

  function applyBrush(x, y) {
    const radius = (stroke.width - 1) / 2;
    const startX = Math.max(0, Math.ceil(x - radius));
    const endX = Math.min(canvas.width - 1, Math.floor(x + radius));
    const startY = Math.max(0, Math.ceil(y - radius));
    const endY = Math.min(canvas.height - 1, Math.floor(y + radius));
    const pixels = active[stroke.layer];
    for (let row = startY; row <= endY; row++) {
      for (let column = startX; column <= endX; column++) {
        const index = row * canvas.width + column;
        if ((column - x) ** 2 + (row - y) ** 2 > radius ** 2 || pixels[index] === stroke.value) continue;
        if (!stroke.before.has(index)) stroke.before.set(index, pixels[index]);
        pixels[index] = stroke.value;
      }
    }
  }

  function strokeAt(event) {
    const rect = canvas.getBoundingClientRect();
    const x = Math.floor((event.clientX - rect.left) / rect.width * canvas.width);
    const y = Math.floor((event.clientY - rect.top) / rect.height * canvas.height);
    if (x < 0 || x >= canvas.width || y < 0 || y >= canvas.height) {
      stroke.last = null;
      return;
    }
    const [oldX, oldY] = stroke.last || [x, y];
    const steps = Math.max(Math.abs(x - oldX), Math.abs(y - oldY), 1);
    for (let k = 1; k <= steps; k++) {
      applyBrush(Math.round(oldX + (x - oldX) * k / steps), Math.round(oldY + (y - oldY) * k / steps));
    }
    stroke.last = [x, y];
    queueDraw();
  }

  function finishStroke() {
    if (!stroke) return;
    const completedStroke = stroke;
    stroke = null;
    if (completedStroke.before.size) {
      active.history.push(completedStroke);
      saveEdit();
    }
  }

  function undo() {
    finishStroke();
    const last = active?.history.pop();
    if (!last) return;
    for (const [i, value] of last.before) active[last.layer][i] = value;
    queueDraw();
    saveEdit();
  }

  function reset() {
    if (!active || !window.confirm('恢复这张裁片的预标注和保线建议？这会清除当前裁片的修改。')) return;
    active.labels.set(active.baseLabels);
    active.keep.set(active.baseKeep);
    active.history = [];
    saveEdit();
    queueDraw();
  }

  const nav = lookup('regions');
  let split;
  for (const [i, roi] of regions.entries()) {
    if (split !== roi.split) {
      split = roi.split;
      const title = document.createElement('h2');
      title.textContent = split === 'tune' ? '开发集' : '留出集';
      nav.append(title);
    }
    const button = document.createElement('button');
    button.className = 'region-tab';
    const dot = document.createElement('span');
    dot.className = 'done-mark';
    dot.setAttribute('aria-hidden', 'true');
    button.append(dot, roi.title);
    button.addEventListener('click', () => load(i));
    nav.append(button);
    buttons.push(button);
  }

  const palette = lookup('palette');
  for (const choice of choices) {
    const button = document.createElement('button');
    button.setAttribute('aria-pressed', 'false');
    const swatch = document.createElement('span');
    swatch.className = choice.color ? 'swatch' : 'swatch ignore';
    if (choice.color) swatch.style.setProperty('--swatch', `rgb(${choice.color.join(',')})`);
    swatch.setAttribute('aria-hidden', 'true');
    button.append(swatch, choice.name);
    button.addEventListener('click', () => {
      if (brush) brush.button.setAttribute('aria-pressed', 'false');
      brush = {...choice, button};
      button.setAttribute('aria-pressed', 'true');
      if (choice.keep) {
        lookup('show-keep').checked = true;
        queueDraw();
      } else if (Number(lookup('opacity').value) === 0) {
        lookup('opacity').value = 46;
        queueDraw();
      }
    });
    palette.append(button);
  }

  canvas.addEventListener('pointerdown', event => {
    if (!active || stroke || event.button !== 0) return;
    if (!brush) {
      status('先在画布上方选择要绘制的分区或保线画笔。');
      return;
    }
    canvas.setPointerCapture(event.pointerId);
    stroke = {pointer: event.pointerId, layer: brush.keep ? 'keep' : 'labels', value: brush.value,
      width: Number(lookup('brush-size').value), before: new Map(), last: null};
    strokeAt(event);
  });
  canvas.addEventListener('pointermove', event => {
    if (stroke?.pointer === event.pointerId) strokeAt(event);
  });
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    canvas.addEventListener(type, event => {
      if (stroke?.pointer === event.pointerId) finishStroke();
    });
  }
  lookup('opacity').addEventListener('input', queueDraw);
  lookup('show-keep').addEventListener('change', queueDraw);
  lookup('zoom').addEventListener('change', fit);
  new ResizeObserver(fit).observe(views);
  lookup('brush-size').addEventListener('input', event => { lookup('brush-width').value = `${event.target.value} px`; });
  lookup('undo').addEventListener('click', undo);
  lookup('reset').addEventListener('click', reset);
  document.addEventListener('keydown', event => {
    if ((event.ctrlKey || event.metaKey) && !event.shiftKey && event.key.toLowerCase() === 'z' &&
        !['INPUT', 'SELECT', 'TEXTAREA'].includes(event.target.tagName)) {
      event.preventDefault();
      undo();
    }
  });
  lookup('previous').addEventListener('click', () => load(current - 1));
  lookup('next').addEventListener('click', () => load(current + 1));
  lookup('retry').addEventListener('click', () => { status('正在重新载入…'); load(current); });
  lookup('confirm').addEventListener('click', () => {
    finishStroke();
    if (!active) return;
    const roi = regions[current];
    const state = record(roi.id);
    records.set(roi.id, {...state, confirmed: !state.confirmed});
    syncControls();
    const saved = saveLocal();
    if (!state.confirmed) {
      const next = regions.findIndex((region, i) => i > current && !record(region.id).confirmed);
      const pending = next >= 0 ? next : regions.findIndex(region => !record(region.id).confirmed);
      if (pending >= 0) load(pending);
      status(pending >= 0 ? '已确认上一张裁片。' : '所有裁片已确认。点「确认整包并导出」。');
    } else {
      status('已取消这张裁片的确认。');
    }
    if (!saved) status('浏览器暂时无法自动保存，请点「保存草稿」。', true);
  });
  lookup('finalize').addEventListener('click', () => {
    finishStroke();
    if (regions.some(roi => !record(roi.id).confirmed)) return;
    download(true);
  });
  lookup('save-draft').addEventListener('click', () => { finishStroke(); download(false); });
  lookup('open-draft').addEventListener('click', () => lookup('draft-file').click());
  lookup('draft-file').addEventListener('change', async event => {
    const file = event.target.files[0];
    event.target.value = '';
    if (!file) return;
    try {
      const imported = extractRecords(JSON.parse(await file.text()));
      if (records.size && !window.confirm('以文件中的记录替换当前审阅进度？')) return;
      records = imported;
      status('已读取草稿。');
      persist();
      load(Math.max(0, regions.findIndex(roi => !record(roi.id).confirmed)));
    } catch (error) {
      status(`无法读取草稿。${error.message}`, true);
    }
  });

  try {
    const stored = localStorage.getItem(storeKey);
    if (stored) records = extractRecords(JSON.parse(stored));
  } catch {
    status('浏览器没有可读取的自动草稿。可从「读取草稿」恢复已导出的文件。', true);
  }
  load(Math.max(0, regions.findIndex(roi => !record(roi.id).confirmed)));
}

startReview(window.GAID_REVIEW);
