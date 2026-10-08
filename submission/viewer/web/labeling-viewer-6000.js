(() => {
  'use strict';

  const $ = id => document.getElementById(id);
  const viewport = $('viewport');
  const canvas = $('canvas');
  const displayContext = canvas.getContext('2d', {alpha: false});
  let context = displayContext;
  let renderSize = null;
  const backgroundBuffer = document.createElement('canvas');
  const backgroundContext = backgroundBuffer.getContext('2d', {alpha: false});
  const liveLabelBuffer = document.createElement('canvas');
  const liveLabelContext = liveLabelBuffer.getContext('2d');
  let backgroundKey = '';
  const labelBufferState = new WeakMap();
  const strokeGeometry = new WeakMap();
  let orderedPredictionFamilies = null;
  const edgeBuffer = document.createElement('canvas');
  const edgeContext = edgeBuffer.getContext('2d', {alpha: true});
  const inkBuffer = document.createElement('canvas');
  const inkContext = inkBuffer.getContext('2d', {alpha: true});
  const verifiedBuffer = document.createElement('canvas');
  const verifiedContext = verifiedBuffer.getContext('2d', {alpha: true});
  const layerNames = {ink: 'Ink', supervision: 'Supervision', verified_background: 'Verified background'};
  const supervisionBuffer = document.createElement('canvas');
  const supervisionContext = supervisionBuffer.getContext('2d', {alpha: true});
  const segmentSelect = $('segment');
  const cropSelect = $('crop');
  const methodSelect = $('composite-method');
  const predictionModeSelect = $('prediction-view-mode');
  const startSlider = $('slice-start');
  const endSlider = $('slice-end');
  const brushCursor = $('brush-cursor');
  const rawCache = new Map();
  const predictionCache = new Map();
  const archiveCache = new Map();
  const archiveBuffer = document.createElement('canvas');
  const archiveContext = archiveBuffer.getContext('2d');
  let archiveBufferKey = '';
  let archiveRecords = [];
  let archiveAvailable = false;

  let manifest = null;
  let segments = [];
  let current = null;
  let currentCrop = null;
  let annotation = null;
  let serverAnnotationSha = null;
  let recoveryDraft = null;
  let redoStack = [];
  let sessionFloor = 0;
  let annotationRequest = 0;
  let scale = 1;
  let fitScale = 1;
  let offsetX = 0;
  let offsetY = 0;
  let isFit = true;
  let frame = 0;
  let tool = 'draw';
  let activeLayer = 'ink';
  const layerBrushSizes = {ink: 72, supervision: 72, verified_background: 72};
  let spaceHeld = false;
  let dragging = null;
  let activePointerId = null;
  let activeStroke = null;
  let selectedSquare = null;
  let trainingCheck = null;
  let ruler = {x: 0, y: 0, lengthMm: 10, angleDeg: 0};
  let compositeSelection = {start: 6, end: 9, method: 'max'};
  let compositeTimer = 0;
  let originalPreviewHeld = false;
  const flickerState = {running: false, ready: false, layer: 6, timer: 0, rate: 2};
  let editRevision = 0;
  let savedRevision = 0;
  let saveTimer = 0;
  let savePromise = Promise.resolve();
  let saving = false;
  const predictionState = new Map();
  const cracklePresets = {
    original: {brightness: 100, contrast: 100, invert: false, edge: 0, radius: 1.2, label: 'Original'},
    'crackle-scan': {brightness: 92, contrast: 184, invert: false, edge: 32, radius: 1.1, label: 'Crackle scan'},
    'deep-contrast': {brightness: 76, contrast: 244, invert: false, edge: 18, radius: 1.4, label: 'Deep contrast'},
    'inverted-crackle': {brightness: 104, contrast: 204, invert: true, edge: 34, radius: 1.1, label: 'Inverted'},
    'edge-study': {brightness: 94, contrast: 142, invert: false, edge: 86, radius: 1.8, label: 'Fine-edge study'},
  };

  function imageWidth() { return currentCrop?.width || manifest?.crop_width || 6000; }
  function imageHeight() { return currentCrop?.height || manifest?.crop_height || 6000; }
  function pixelsPerMillimeter() { return 1000 / (manifest.microns_per_pixel); }
  function formatArea(areaCm2) { return Number(areaCm2).toFixed(2); }
  function formatCoverage(fraction) { return (100 * Number(fraction)).toFixed(1); }
  function dirty() { return editRevision > savedRevision; }
  function scheduleRender() { if (!frame) frame = requestAnimationFrame(render); }

  function brushSizeStorageKey() {
    return `scroll-label-studio:${manifest?.project_id}:brush-sizes:${manifest?.label_set_id || 'unversioned'}`;
  }

  function normalizeBrushSize(value) {
    const input = $('brush-size');
    const step = Number(input.step) || 1;
    const minimum = Number(input.min);
    const maximum = Number(input.max);
    const clamped = Math.max(minimum, Math.min(maximum, Number(value) || 72));
    return Math.round(clamped / step) * step;
  }

  function updateBrushSizeControl() {
    const size = normalizeBrushSize(layerBrushSizes[activeLayer]);
    layerBrushSizes[activeLayer] = size;
    $('brush-size').value = String(size);
    $('brush-size-label').textContent = `${layerNames[activeLayer]} brush`;
    $('brush-size-value').textContent = `${size} px`;
    $('ink-layer-detail').textContent = `red · ${layerBrushSizes.ink} px brush`;
    $('verified_background-layer-detail').textContent = `verified non-ink · green · ${layerBrushSizes.verified_background} px brush`;
    $('supervision-layer-detail').textContent = `below ink · blue · ${layerBrushSizes.supervision} px brush`;
  }

  function storeLayerBrushSizes() {
    try { localStorage.setItem(brushSizeStorageKey(), JSON.stringify(layerBrushSizes)); } catch (_) {}
  }

  function loadLayerBrushSizes() {
    try {
      const stored = JSON.parse(localStorage.getItem(brushSizeStorageKey()) || '{}');
      for (const layer of ['ink', 'supervision', 'verified_background']) {
        if (Number.isFinite(Number(stored[layer]))) layerBrushSizes[layer] = normalizeBrushSize(stored[layer]);
      }
    } catch (_) {}
    updateBrushSizeControl();
  }

  function setLayerBrushSize(value) {
    layerBrushSizes[activeLayer] = normalizeBrushSize(value);
    updateBrushSizeControl();
    storeLayerBrushSizes();
  }

  function trimCache(cache, limit) {
    while (cache.size > limit) {
      const key = cache.keys().next().value;
      const item = cache.get(key);
      cache.delete(key);
      item.source.onload = item.source.onerror = null;
      item.source.src = ''; // release decoded pixels and cancel obsolete in-flight requests
    }
  }

  function requestImage(cache, url, limit) {
    if (cache.has(url)) {
      const item = cache.get(url);
      cache.delete(url);
      cache.set(url, item); // retain recently used models when toggling
      return item;
    }
    const image = new Image();
    const item = {source: image, url, ready: false, failed: false};
    image.decoding = 'async';
    image.onload = () => { item.ready = true; scheduleRender(); };
    image.onerror = () => { item.failed = true; scheduleRender(); };
    image.src = url;
    cache.set(url, item);
    trimCache(cache, limit);
    return item;
  }

  function flickerLayer() {
    return flickerState.layer;
  }

  function activeRawSelection() {
    if (!flickerState.running || !flickerState.ready) return compositeSelection;
    const layer = flickerLayer();
    return {start: layer, end: layer, method: 'max'};
  }

  function rawUrl(selection = activeRawSelection()) {
    const query = new URLSearchParams({
      start: selection.start,
      end: selection.end,
      method: selection.method,
      window: $('ct-window').value,
    });
    return `/api/labeling-crops/raw/${current.id}/${currentCrop.id}.png?${query}`;
  }

  function installedPredictionFamilies() {
    if (orderedPredictionFamilies) return orderedPredictionFamilies;
    const families = [...(manifest?.prediction_families || [])];
    if (manifest?.training_pipeline?.id === 'v8in') {
      const rank = family => family.id === 'expanded9' ? 0 : family.id === 'studio' ? 1
        : /^youssef-round-\d+$/.test(family.id) ? Number(family.id.split('-').pop())+2 : Infinity;
      families.sort((a, b) => rank(a)-rank(b));
    }
    return orderedPredictionFamilies = families.map(family => ({
      ...family, shortcut: family.shortcut || '',
    }));
  }

  function predictionAvailable(familyId) {
    return Boolean(currentCrop?.prediction_available?.[familyId]);
  }

  function predictionVisible(familyId) {
    const state = predictionState.get(familyId);
    return Boolean(state?.checkbox.checked && predictionAvailable(familyId));
  }

  function predictionUrl(familyId) {
    const query = new URLSearchParams({mode: predictionModeSelect.value, stretch: $('prediction-range').value});
    return `/api/labeling-crops/atlas-overlay/${familyId}/${current.id}/${currentCrop.id}.png?${query}`;
  }

  function drawVisibleImage(target, source, dx = offsetX, dy = offsetY) {
    // Clip the source before applying filters or uploading a zoomed image to the canvas.
    const nativeWidth = imageWidth(), nativeHeight = imageHeight();
    const left = Math.max(0, -dx / scale), top = Math.max(0, -dy / scale);
    const right = Math.min(nativeWidth, ((renderSize?.width || viewport.clientWidth) - dx) / scale);
    const bottom = Math.min(nativeHeight, ((renderSize?.height || viewport.clientHeight) - dy) / scale);
    if (right <= left || bottom <= top) return;
    const sx = (source.naturalWidth || source.width) / nativeWidth;
    const sy = (source.naturalHeight || source.height) / nativeHeight;
    target.drawImage(source, left * sx, top * sy, (right - left) * sx, (bottom - top) * sy,
      dx + left * scale, dy + top * scale, (right - left) * scale, (bottom - top) * scale);
  }

  function drawImageItem(item, opacity) {
    if (!item?.ready) return;
    context.save();
    context.filter = 'none';
    context.globalAlpha = opacity;
    drawVisibleImage(context, item.source);
    context.restore();
  }

  function archiveCropsHere() {
    if (!currentCrop) return [];
    return archiveRecords.filter(record => {
      if (record.segment_id !== current.id) return false;
      const [x, y, width, height] = record.crop_xywh;
      return x < currentCrop.x + imageWidth() && x + width > currentCrop.x
        && y < currentCrop.y + imageHeight() && y + height > currentCrop.y;
    });
  }

  function updateArchiveControls() {
    const available = archiveAvailable && archiveCropsHere().length > 0;
    $('show-archive').disabled = !archiveAvailable;
    $('archive-opacity').disabled = !available;
    $('archive-status').textContent = !archiveAvailable ? 'Archive unavailable'
      : available ? 'Original crop coordinates · read-only' : 'No Reference labels in this region';
    updateOverlayTag();
  }

  function toggleArchive() {
    if (!archiveAvailable) return;
    $('show-archive').checked = !$('show-archive').checked;
    updateArchiveControls();
  }

  function drawArchiveLabels(layers, dpr, width, height) {
    if (!layers.length) return;
    const key = JSON.stringify([current.id, currentCrop.id, currentCrop.x, currentCrop.y,
      scale, offsetX, offsetY, width, height, dpr, layers.map(({item}) => [item.url, item.ready])]);
    if (key !== archiveBufferKey) {
      ensureBufferSize(archiveBuffer, Math.round(width * dpr), Math.round(height * dpr));
      archiveContext.setTransform(dpr, 0, 0, dpr, 0, 0);
      archiveContext.clearRect(0, 0, width, height);
      archiveContext.imageSmoothingEnabled = scale < 1;
      // Compose at full opacity first so overlapping archived crops don't darken twice.
      for (const {record, item} of layers) {
        if (!item.ready) continue;
        const [x, y, cropWidth, cropHeight] = record.crop_xywh;
        if (item.source.naturalWidth !== cropWidth || item.source.naturalHeight !== cropHeight) continue;
        const left = Math.max(x, currentCrop.x, currentCrop.x - offsetX / scale);
        const top = Math.max(y, currentCrop.y, currentCrop.y - offsetY / scale);
        const right = Math.min(x + cropWidth, currentCrop.x + imageWidth(), currentCrop.x + (width - offsetX) / scale);
        const bottom = Math.min(y + cropHeight, currentCrop.y + imageHeight(), currentCrop.y + (height - offsetY) / scale);
        if (right <= left || bottom <= top) continue;
        // Archived pixels -> full-segment pixels -> current crop -> viewport.
        archiveContext.drawImage(item.source, left - x, top - y, right - left, bottom - top,
          offsetX + (left - currentCrop.x) * scale, offsetY + (top - currentCrop.y) * scale,
          (right - left) * scale, (bottom - top) * scale);
      }
      archiveBufferKey = key;
    }
    context.save();
    context.globalAlpha = Number($('archive-opacity').value) / 100;
    context.drawImage(archiveBuffer, 0, 0, width, height);
    context.restore();
  }

  function visualValues() {
    return {
      brightness: Number($('raw-brightness').value),
      contrast: Number($('raw-contrast').value),
      invert: $('raw-invert').checked,
      edge: Number($('edge-amount').value),
      radius: Number($('edge-radius').value),
    };
  }

  function enhancementBypassed() {
    return originalPreviewHeld || $('crackle-preset').value === 'original';
  }

  function rawFilter(values = visualValues()) {
    if (enhancementBypassed()) return 'none';
    return `grayscale(1) brightness(${values.brightness}%) contrast(${values.contrast}%) invert(${values.invert ? 100 : 0}%)`;
  }

  function ensureBufferSize(buffer, pixelWidth, pixelHeight) {
    if (buffer.width !== pixelWidth || buffer.height !== pixelHeight) {
      buffer.width = pixelWidth;
      buffer.height = pixelHeight;
    }
  }

  function drawEnhancedRaw(item, dpr, width, height) {
    if (!item?.ready) return;
    const values = visualValues();
    const filter = rawFilter(values);
    context.save();
    context.filter = filter;
    context.globalAlpha = 1;
    drawVisibleImage(context, item.source);
    context.restore();

    if (enhancementBypassed() || values.edge <= 0) return;
    ensureBufferSize(edgeBuffer, Math.max(1, Math.round(width * dpr)), Math.max(1, Math.round(height * dpr)));
    edgeContext.setTransform(dpr, 0, 0, dpr, 0, 0);
    edgeContext.clearRect(0, 0, width, height);
    edgeContext.save();
    edgeContext.beginPath();
    edgeContext.rect(offsetX, offsetY, imageWidth() * scale, imageHeight() * scale);
    edgeContext.clip();
    edgeContext.imageSmoothingEnabled = scale < 1;
    edgeContext.filter = 'grayscale(1)';
    edgeContext.globalCompositeOperation = 'source-over';
    drawVisibleImage(edgeContext, item.source);
    edgeContext.globalCompositeOperation = 'difference';
    drawVisibleImage(edgeContext, item.source, offsetX + values.radius, offsetY + values.radius * .67);
    edgeContext.restore();

    context.save();
    context.globalAlpha = values.edge / 100;
    context.globalCompositeOperation = 'screen';
    context.filter = 'brightness(600%)';
    context.drawImage(edgeBuffer, 0, 0, width, height);
    context.restore();
  }

  function strokeBox(stroke) {
    if (stroke.mode.includes('_rect_')) {
      const [x, y] = stroke.points[0];
      return [x, y, x + stroke.width, y + stroke.width];
    }
    const cached = strokeGeometry.get(stroke);
    if (cached?.count === stroke.points.length) return cached.box;
    const radius = Number(stroke.width) / 2 + 2;
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const [x, y] of stroke.points) {
      minX = Math.min(minX, x - radius);
      minY = Math.min(minY, y - radius);
      maxX = Math.max(maxX, x + radius);
      maxY = Math.max(maxY, y + radius);
    }
    const box = [minX, minY, maxX, maxY];
    strokeGeometry.set(stroke, {count: stroke.points.length, box});
    return box;
  }

  function strokeIntersectsCrop(stroke) {
    const [minX, minY, maxX, maxY] = strokeBox(stroke);
    // Include the minimum display brush radius plus antialiasing at low zoom.
    const margin = 2 / scale;
    const left = currentCrop.x + Math.max(0, -offsetX / scale) - margin;
    const top = currentCrop.y + Math.max(0, -offsetY / scale) - margin;
    const right = currentCrop.x + Math.min(imageWidth(), (viewport.clientWidth - offsetX) / scale) + margin;
    const bottom = currentCrop.y + Math.min(imageHeight(), (viewport.clientHeight - offsetY) / scale) + margin;
    return maxX >= left && minX < right && maxY >= top && minY < bottom;
  }

  function strokeLayerAction(mode, layer) {
    if (mode === 'unknown_erase') return 'erase';
    if (mode.startsWith('supervision_rect_')) return layer === 'supervision' ? (mode.endsWith('_draw') ? 'draw' : 'erase') : null;
    if (layer === 'verified_background') {
      if (mode === 'verified_background_draw') return 'draw';
      if (mode === 'verified_background_erase') return 'erase';
      return null;
    }
    if (layer === 'ink') {
      if (['ink', 'ink_draw'].includes(mode)) return 'draw';
      if (['background', 'erase', 'ink_erase'].includes(mode)) return 'erase';
      return null;
    }
    if (['ink', 'background', 'supervision_draw'].includes(mode)) return 'draw';
    if (['erase', 'supervision_erase'].includes(mode)) return 'erase';
    return null;
  }

  function drawLabelStroke(targetContext, stroke, layer) {
    if (!stroke.points?.length || !strokeIntersectsCrop(stroke)) return;
    const action = strokeLayerAction(stroke.mode, layer);
    if (!action) return;
    if (stroke.mode.includes('_rect_')) {
      const [x, y] = stroke.points[0];
      targetContext.save();
      targetContext.globalCompositeOperation = action === 'erase' ? 'destination-out' : 'source-over';
      targetContext.fillStyle = '#22d3ee';
      targetContext.fillRect(offsetX + (x-currentCrop.x)*scale, offsetY + (y-currentCrop.y)*scale,
                             stroke.width*scale, stroke.width*scale);
      targetContext.restore();
      return;
    }
    const geometry = strokeGeometry.get(stroke);
    if (!geometry.path) {
      const path = new Path2D();
      if (stroke.points.length === 1) {
        const [x, y] = stroke.points[0];
        path.arc(x, y, 1, 0, Math.PI * 2);
      } else {
        path.moveTo(...stroke.points[0]);
        for (let i = 1; i < stroke.points.length; i++) path.lineTo(...stroke.points[i]);
      }
      geometry.path = path;
    }
    const width = Math.max(.7 / scale, Number(stroke.width));
    targetContext.save();
    targetContext.translate(offsetX - currentCrop.x * scale, offsetY - currentCrop.y * scale);
    targetContext.scale(scale, scale);
    targetContext.globalCompositeOperation = action === 'erase' ? 'destination-out' : 'source-over';
    targetContext.strokeStyle = layer === 'verified_background' ? '#65ef96' : layer === 'supervision' ? '#22d3ee' : '#ff493d';
    targetContext.fillStyle = targetContext.strokeStyle;
    targetContext.lineWidth = width;
    targetContext.lineCap = 'round';
    targetContext.lineJoin = 'round';
    if (stroke.points.length === 1) {
      const [x, y] = stroke.points[0];
      targetContext.beginPath();
      targetContext.arc(x, y, width / 2, 0, Math.PI * 2);
      targetContext.fill();
    } else targetContext.stroke(geometry.path);
    targetContext.restore();
  }

  function renderLabelBuffer(targetBuffer, targetContext, layer, dpr, width, height) {
    const pixelWidth = Math.max(1, Math.round(width * dpr));
    const pixelHeight = Math.max(1, Math.round(height * dpr));
    const key = [current.id, currentCrop.id, currentCrop.x, currentCrop.y, scale, offsetX, offsetY, pixelWidth, pixelHeight, dpr].join('|');
    const strokes = annotation?.strokes || [];
    const live = activeStroke && strokes[strokes.length - 1] === activeStroke ? activeStroke : null;
    const count = strokes.length - (live ? 1 : 0);
    let cached = labelBufferState.get(targetBuffer);
    const append = cached && cached.key === key && cached.annotation === annotation && cached.count <= count
      && (!cached.count || cached.last === strokes[cached.count - 1]);
    if (!append) {
      ensureBufferSize(targetBuffer, pixelWidth, pixelHeight);
      targetContext.setTransform(dpr, 0, 0, dpr, 0, 0);
      targetContext.clearRect(0, 0, width, height);
      cached = {key, annotation, count: 0, last: null};
    }
    // Reuse finished strokes; only newly committed strokes touch this buffer.
    targetContext.save();
    targetContext.beginPath();
    targetContext.rect(offsetX, offsetY, imageWidth() * scale, imageHeight() * scale);
    targetContext.clip();
    for (let i = cached.count; i < count; i++) drawLabelStroke(targetContext, strokes[i], layer);
    targetContext.restore();
    cached.count = count;
    cached.last = strokes[count - 1];
    labelBufferState.set(targetBuffer, cached);
    if (!live || !strokeLayerAction(live.mode, layer)) return targetBuffer;

    // Draw the live stroke separately so erasing previews correctly without replaying history.
    ensureBufferSize(liveLabelBuffer, pixelWidth, pixelHeight);
    liveLabelContext.setTransform(1, 0, 0, 1, 0, 0);
    liveLabelContext.clearRect(0, 0, pixelWidth, pixelHeight);
    liveLabelContext.drawImage(targetBuffer, 0, 0);
    liveLabelContext.setTransform(dpr, 0, 0, dpr, 0, 0);
    liveLabelContext.save();
    liveLabelContext.beginPath();
    liveLabelContext.rect(offsetX, offsetY, imageWidth() * scale, imageHeight() * scale);
    liveLabelContext.clip();
    drawLabelStroke(liveLabelContext, live, layer);
    liveLabelContext.restore();
    return liveLabelBuffer;
  }

  function drawImagery(raw, predictionLayers, probabilityOnly, dpr, width, height) {
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.globalAlpha = 1;
    context.fillStyle = '#000';
    context.fillRect(0, 0, width, height);
    context.imageSmoothingEnabled = scale < 1;
    if (!probabilityOnly) drawEnhancedRaw(raw, dpr, width, height);
    for (const layer of predictionLayers) {
      drawImageItem(layer.item, probabilityOnly ? 1 : Number(layer.state.opacity.value) / 100);
    }
  }

  async function exportNative() {
    const button = $('export-native'), status = $('native-export-status');
    if (!currentCrop || button.disabled) return;
    button.disabled = true;
    status.textContent = 'Preparing native PNG…';
    try {
      const families = predictionModeSelect.value === 'raw' ? [] : installedPredictionFamilies().filter(f => predictionVisible(f.id));
      const layers = families.map(f => ({state: predictionState.get(f.id), item: requestImage(predictionCache, predictionUrl(f.id), Math.max(3,families.length))}));
      const probabilityOnly = predictionModeSelect.value === 'probability' && layers.length > 0;
      const raw = probabilityOnly ? null : requestImage(rawCache,rawUrl(),3);
      await Promise.all([...(raw ? [raw] : []),...layers.map(l => l.item)].map(async item => {
        await item.source.decode(); item.ready = true;
        if (item.source.naturalWidth !== imageWidth() || item.source.naturalHeight !== imageHeight()) throw new Error('Native asset size mismatch');
      }));
      const output = document.createElement('canvas');
      output.width = imageWidth(); output.height = imageHeight();
      const saved = {context,scale,offsetX,offsetY,renderSize};
      try {
        context = output.getContext('2d',{alpha:false});
        scale = 1; offsetX = 0; offsetY = 0;
        renderSize = {width:output.width,height:output.height};
        drawImagery(raw,layers,probabilityOnly,1,output.width,output.height);
        if ($('show-ruler').checked) drawRuler();
      } finally {
        ({context,scale,offsetX,offsetY,renderSize} = saved);
      }
      const blob = await new Promise(resolve => output.toBlob(resolve,'image/png'));
      if (!blob) throw new Error('PNG export failed');
      const url = URL.createObjectURL(blob), link = document.createElement('a');
      link.href = url; link.download = `${current.id}-legacyuv20-v1.png`;
      link.click(); setTimeout(() => URL.revokeObjectURL(url),60000);
      status.textContent = `${output.width} × ${output.height} PNG exported`;
    } catch (error) { status.textContent = `Export failed: ${error.message}`; }
    finally { button.disabled = false; scheduleRender(); }
  }

  function render() {
    frame = 0;
    const dpr = window.devicePixelRatio || 1;
    const width = viewport.clientWidth;
    const height = viewport.clientHeight;
    const pixelWidth = Math.max(1, Math.round(width * dpr));
    const pixelHeight = Math.max(1, Math.round(height * dpr));
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
    }
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.fillStyle = '#04070a';
    context.fillRect(0, 0, width, height);
    if (!currentCrop) return;

    const families = installedPredictionFamilies();
    const visibleFamilies = predictionModeSelect.value === 'raw' ? [] : families.filter(family => predictionVisible(family.id));
    const predictionLayers = visibleFamilies.map(family => ({
        state: predictionState.get(family.id),
        item: requestImage(predictionCache, predictionUrl(family.id), Math.max(3, visibleFamilies.length)),
      }));
    const showProbabilityOnly = predictionModeSelect.value === 'probability' && predictionLayers.length > 0;
    const raw = showProbabilityOnly ? null : requestImage(rawCache, rawUrl(), flickerState.running ? 3 : 2);
    trimCache(predictionCache, Math.max(3, visibleFamilies.length));
    trimCache(rawCache, flickerState.running ? 3 : 2);
    const archiveLayers = $('show-archive').checked ? archiveCropsHere().map(record => ({
      record, item: requestImage(archiveCache, record.url, Math.max(2, archiveCropsHere().length)),
    })) : [];
    const requested = [...(raw ? [raw] : []), ...predictionLayers.map(layer => layer.item), ...archiveLayers.map(layer => layer.item)];
    const ready = requested.filter(item => item.ready).length;
    const failed = requested.filter(item => item.failed).length;

    const nextBackgroundKey = JSON.stringify([current.id, currentCrop.id, scale, offsetX, offsetY, pixelWidth, pixelHeight,
      raw?.url, raw?.ready, enhancementBypassed(), visualValues(),
      predictionLayers.map(layer => [layer.item.url, layer.item.ready, layer.state.opacity.value])]);
    if (nextBackgroundKey !== backgroundKey) {
      ensureBufferSize(backgroundBuffer, pixelWidth, pixelHeight);
      context = backgroundContext;
      try {
        drawImagery(raw, predictionLayers, showProbabilityOnly, dpr, width, height);
      } finally { context = displayContext; }
      backgroundKey = nextBackgroundKey;
    }
    context.drawImage(backgroundBuffer, 0, 0, width, height);
    context.globalAlpha = 1;

    if (annotation) {
      if ($('show-supervision').checked) {
        const labels = renderLabelBuffer(supervisionBuffer, supervisionContext, 'supervision', dpr, width, height);
        context.globalAlpha = Number($('supervision-opacity').value) / 100;
        context.drawImage(labels, 0, 0, width, height);
      }
      if ($('show-ink').checked) {
        const labels = renderLabelBuffer(inkBuffer, inkContext, 'ink', dpr, width, height);
        context.globalAlpha = Number($('ink-opacity').value) / 100;
        context.drawImage(labels, 0, 0, width, height);
      }
      if ($('show-verified_background').checked) {
        const labels = renderLabelBuffer(verifiedBuffer, verifiedContext, 'verified_background', dpr, width, height);
        context.globalAlpha = Number($('verified_background-opacity').value) / 100;
        context.drawImage(labels, 0, 0, width, height);
      }
      context.globalAlpha = 1;
    }
    drawArchiveLabels(archiveLayers, dpr, width, height);
    drawTrainingSquares();
    if ($('show-ruler').checked) drawRuler();

    const zoomPercent = scale * 100;
    $('zoom-level').textContent = `${isFit ? 'Fit · ' : ''}${zoomPercent >= 10 ? zoomPercent.toFixed(0) : zoomPercent.toFixed(1)}%`;
    $('loading').hidden = ready === requested.length || failed > 0;
    $('loading').textContent = failed ? 'One or more native assets are unavailable.' : 'Loading native crop…';
    $('asset-status').textContent = `${ready}/${requested.length} native image assets${failed ? ` · ${failed} unavailable` : ''}`;
  }

  function layerName(index) { return current?.layer_names[index] || String(index).padStart(2, '0'); }

  function visualPresetLabel() {
    const preset = $('crackle-preset').value;
    return cracklePresets[preset]?.label || 'Custom';
  }

  function updateCompositeTag() {
    const selection = activeRawSelection();
    const startName = layerName(selection.start);
    const endName = layerName(selection.end);
    const base = flickerState.running
      ? flickerState.ready ? `SLICE ${startName} · FLICKER` : `PREPARING ${layerName(compositeSelection.start)} → ${layerName(compositeSelection.end)}`
      : `${methodSelect.options[methodSelect.selectedIndex].text.toUpperCase()} · ${startName}–${endName}`;
    const visual = enhancementBypassed() ? 'ORIGINAL' : visualPresetLabel().toUpperCase();
    $('composite-tag').textContent = `${base} · ${visual}`;
    $('surface-menu-summary').textContent = flickerState.running
      ? `${layerName(compositeSelection.start)} → ${layerName(compositeSelection.end)} ↻${flickerState.ready ? '' : ' · loading'} · ${visualPresetLabel()}`
      : `${methodSelect.value.toUpperCase()} · ${startName}–${endName} · ${visualPresetLabel()}`;
  }

  function updateVisualOutputs(markCustom = false) {
    if (markCustom && $('crackle-preset').value !== 'custom') $('crackle-preset').value = 'custom';
    $('raw-brightness-value').textContent = `${$('raw-brightness').value}%`;
    $('raw-contrast-value').textContent = `${$('raw-contrast').value}%`;
    $('edge-amount-value').textContent = `${$('edge-amount').value}%`;
    $('edge-radius-value').textContent = `${Number($('edge-radius').value).toFixed(1)} px`;
    updateCompositeTag();
    scheduleRender();
  }

  function applyVisualPreset(name) {
    const preset = cracklePresets[name];
    if (!preset) return;
    $('raw-brightness').value = String(preset.brightness);
    $('raw-contrast').value = String(preset.contrast);
    $('raw-invert').checked = preset.invert;
    $('edge-amount').value = String(preset.edge);
    $('edge-radius').value = String(preset.radius);
    updateVisualOutputs(false);
  }

  function stopFlicker() {
    clearTimeout(flickerState.timer);
    flickerState.running = false;
    flickerState.ready = false;
    flickerState.layer = compositeSelection.start;
    $('toggle-slice-flicker').classList.remove('active');
    $('toggle-slice-flicker').textContent = 'Flicker slices ';
    const shortcut = document.createElement('kbd');
    shortcut.textContent = 'V';
    $('toggle-slice-flicker').append(shortcut);
    updateCompositeTag();
    scheduleRender();
  }

  function nextFlickerLayer(layer) {
    return layer >= compositeSelection.end ? compositeSelection.start : layer + 1;
  }

  function requestFlickerLayer(layer) {
    if (!currentCrop) return null;
    return requestImage(rawCache, rawUrl({start: layer, end: layer, method: 'max'}), 3);
  }

  function primeFlickerSequence() {
    if (!currentCrop || compositeSelection.start === compositeSelection.end) return [];
    const currentItem = requestFlickerLayer(flickerState.layer);
    const nextItem = requestFlickerLayer(nextFlickerLayer(flickerState.layer));
    return [currentItem, nextItem].filter(Boolean);
  }

  function scheduleFlicker() {
    clearTimeout(flickerState.timer);
    if (!flickerState.running) return;
    const currentItem = requestFlickerLayer(flickerState.layer);
    if (currentItem?.failed) {
      stopFlicker();
      return;
    }
    if (!currentItem?.ready) {
      flickerState.timer = setTimeout(scheduleFlicker, 120);
      return;
    }
    if (!flickerState.ready) {
      flickerState.ready = true;
      updateCompositeTag();
      scheduleRender();
    }
    flickerState.timer = setTimeout(() => {
      const nextLayer = nextFlickerLayer(flickerState.layer);
      const nextItem = requestFlickerLayer(nextLayer);
      if (!nextItem?.ready) {
        flickerState.timer = setTimeout(scheduleFlicker, 120);
        return;
      }
      flickerState.layer = nextLayer;
      requestFlickerLayer(nextFlickerLayer(nextLayer));
      updateCompositeTag();
      scheduleRender();
      scheduleFlicker();
    }, 1000 / flickerState.rate);
  }

  function toggleFlicker() {
    if (flickerState.running) {
      stopFlicker();
      return;
    }
    if (compositeSelection.start === compositeSelection.end) return;
    flickerState.running = true;
    flickerState.ready = false;
    flickerState.layer = compositeSelection.start;
    $('toggle-slice-flicker').classList.add('active');
    $('toggle-slice-flicker').textContent = 'Stop sequence ';
    const shortcut = document.createElement('kbd');
    shortcut.textContent = 'V';
    $('toggle-slice-flicker').append(shortcut);
    primeFlickerSequence();
    updateCompositeTag();
    scheduleRender();
    scheduleFlicker();
  }

  function updateSliceRange(changed) {
    let start = Number(startSlider.value);
    let end = Number(endSlider.value);
    if (start > end) {
      if (changed === 'start') end = start;
      else start = end;
    }
    startSlider.value = String(start);
    endSlider.value = String(end);
    const startName = layerName(start);
    const endName = layerName(end);
    $('slice-start-value').textContent = startName;
    $('slice-end-value').textContent = endName;
    $('slice-summary').textContent = `${startName}–${endName} · ${end - start + 1} ${end === start ? 'slice' : 'slices'}`;
    const gapMicrons = Math.abs(end - start) * current.layer_spacing_microns;
    $('flicker-gap').textContent = `${end - start + 1} ${end === start ? 'layer' : 'layers'} · ${gapMicrons.toFixed(2)} µm span`;
    $('toggle-slice-flicker').disabled = start === end;
    clearTimeout(compositeTimer);
    compositeTimer = setTimeout(() => {
      compositeSelection = {start, end, method: methodSelect.value};
      if (flickerState.running && start === end) stopFlicker();
      else if (flickerState.running) {
        flickerState.ready = false;
        flickerState.layer = start;
        primeFlickerSequence();
        scheduleFlicker();
      }
      updateCompositeTag();
      scheduleRender();
    }, 160);
    updateCompositeTag();
  }

  function updateOverlayTag() {
    const visible = [];
    const predictionCount = installedPredictionFamilies().filter(family => predictionVisible(family.id)).length;
    if (predictionCount) {
      visible.push(predictionModeSelect.value === 'probability'
        ? `B/W PROBABILITY${predictionCount === 1 ? '' : ` × ${predictionCount}`}`
        : `${predictionCount} ${predictionCount === 1 ? 'PREDICTION' : 'PREDICTIONS'}`);
    }
    const visibleLabelLayers = [
      $('show-ink').checked ? 'INK' : null,
      $('show-supervision').checked ? 'SUPERVISION' : null,
      $('show-verified_background').checked ? 'VERIFIED BACKGROUND' : null,
    ].filter(Boolean);
    if (visibleLabelLayers.length) visible.push(visibleLabelLayers.join(' + '));
    if ($('show-archive').checked && archiveCropsHere().length) visible.push('REFERENCE LABELS');
    $('overlay-tag').textContent = visible.length ? visible.join(' + ') : 'RAW PAPYRUS';
    $('predictions-menu-summary').textContent = `${predictionCount}/${installedPredictionFamilies().length} ON${predictionModeSelect.value === 'probability' ? ' · B/W' : ''}`;
    scheduleRender();
  }

  function updatePredictionViewMode() {
    const probability = predictionModeSelect.value === 'probability';
    $('prediction-legend').classList.toggle('probability', probability);
    $('prediction-legend-label').textContent = probability ? 'B/W probability' : 'Turbo probability';
    $('prediction-view-note').textContent = probability
      ? 'Original probability on black; opacity and range do not alter B/W values.'
      : 'Atlas Turbo with uniform opacity over CT. Original inference is unchanged.';
    updatePredictionControls();
  }

  function rulerLengthPixels() { return ruler.lengthMm * pixelsPerMillimeter(); }

  function normalizeRulerAngle(angle) {
    const normalized = ((Number(angle) + 180) % 360 + 360) % 360 - 180;
    return normalized === -180 ? 180 : normalized;
  }

  function rulerVector(length = rulerLengthPixels()) {
    const radians = ruler.angleDeg * Math.PI / 180;
    return {dx: Math.cos(radians) * length, dy: Math.sin(radians) * length};
  }

  function rulerCenter() {
    const {dx, dy} = rulerVector();
    return {x: ruler.x + dx / 2, y: ruler.y + dy / 2};
  }

  function placeRulerAtCenter(centerX, centerY) {
    const {dx, dy} = rulerVector();
    ruler.x = centerX - dx / 2;
    ruler.y = centerY - dy / 2;
  }

  function clampRuler() {
    const {dx, dy} = rulerVector();
    const endX = ruler.x + dx;
    const endY = ruler.y + dy;
    const minX = Math.min(ruler.x, endX);
    const maxX = Math.max(ruler.x, endX);
    const minY = Math.min(ruler.y, endY);
    const maxY = Math.max(ruler.y, endY);
    if (minX < 0) ruler.x -= minX;
    else if (maxX > imageWidth()) ruler.x -= maxX - imageWidth();
    if (minY < 0) ruler.y -= minY;
    else if (maxY > imageHeight()) ruler.y -= maxY - imageHeight();
  }

  function updateRulerControls() {
    const angle = Math.round(ruler.angleDeg);
    $('ruler-angle').value = String(angle);
    $('ruler-angle-value').textContent = `${angle}°`;
    $('ruler-orientation').textContent = '↻ Rotate 90°';
    $('ruler-orientation').setAttribute('aria-label', 'Rotate ruler 90 degrees clockwise');
    $('ruler-length-value').textContent = `${ruler.lengthMm} mm`;
    $('ruler-menu-summary').textContent = `${$('show-ruler').checked ? `${ruler.lengthMm} mm` : 'hidden'} · ${angle}°`;
  }

  function resetRuler() {
    placeRulerAtCenter(imageWidth() / 2, imageHeight() * .86);
    clampRuler();
    updateRulerControls();
  }

  function setRulerAngle(angle) {
    const center = rulerCenter();
    ruler.angleDeg = normalizeRulerAngle(angle);
    placeRulerAtCenter(center.x, center.y);
    clampRuler();
    updateRulerControls();
    scheduleRender();
  }

  function rotateRuler() { setRulerAngle(ruler.angleDeg + 90); }

  function drawOutlinedLine(x1, y1, x2, y2, width = 2) {
    context.beginPath();
    context.moveTo(x1, y1);
    context.lineTo(x2, y2);
    context.strokeStyle = '#020406e8';
    context.lineWidth = width + 4;
    context.stroke();
    context.strokeStyle = '#ffd84d';
    context.lineWidth = width;
    context.stroke();
  }

  function drawRuler() {
    const length = rulerLengthPixels() * scale;
    const millimeter = pixelsPerMillimeter() * scale;
    const x = offsetX + ruler.x * scale;
    const y = offsetY + ruler.y * scale;
    const radians = ruler.angleDeg * Math.PI / 180;
    const directionX = Math.cos(radians);
    const directionY = Math.sin(radians);
    const normalX = directionY;
    const normalY = -directionX;
    const endX = x + directionX * length;
    const endY = y + directionY * length;
    context.save();
    context.globalAlpha = 1;
    context.lineCap = 'round';
    drawOutlinedLine(x, y, endX, endY, 2);
    for (let tick = 0; tick <= ruler.lengthMm * 2; tick += 1) {
      const distance = millimeter * tick / 2;
      const major = tick % 2 === 0;
      const tickLength = major ? 12 : 7;
      const tickX = x + directionX * distance;
      const tickY = y + directionY * distance;
      drawOutlinedLine(
        tickX,
        tickY,
        tickX + normalX * tickLength,
        tickY + normalY * tickLength,
        major ? 1.7 : 1.2,
      );
    }
    const everyLabelFits = millimeter >= 24;
    context.font = '700 10px ui-monospace, SFMono-Regular, Menlo, monospace';
    context.textBaseline = 'middle';
    context.textAlign = 'center';
    for (let mm = 0; mm <= ruler.lengthMm; mm += 1) {
      if (!everyLabelFits && mm !== 0 && mm !== ruler.lengthMm && mm !== Math.floor(ruler.lengthMm / 2)) continue;
      const label = mm === ruler.lengthMm ? `${mm} mm` : String(mm);
      const labelX = x + directionX * millimeter * mm + normalX * 17;
      const labelY = y + directionY * millimeter * mm + normalY * 17;
      context.lineWidth = 4;
      context.strokeStyle = '#020406ee';
      context.strokeText(label, labelX, labelY);
      context.fillStyle = '#fff0a8';
      context.fillText(label, labelX, labelY);
    }
    context.beginPath();
    context.arc(x, y, 6, 0, Math.PI * 2);
    context.fillStyle = '#ffd84d';
    context.fill();
    context.lineWidth = 2;
    context.strokeStyle = '#020406';
    context.stroke();
    context.restore();
  }

  function rulerHitTest(clientX, clientY) {
    if (!$('show-ruler').checked || !currentCrop) return false;
    const rect = viewport.getBoundingClientRect();
    const sourceX = (clientX - rect.left - offsetX) / scale;
    const sourceY = (clientY - rect.top - offsetY) / scale;
    const tolerance = 22 / scale;
    const {dx, dy} = rulerVector();
    const lengthSquared = dx * dx + dy * dy;
    const projection = lengthSquared
      ? Math.max(0, Math.min(1, ((sourceX - ruler.x) * dx + (sourceY - ruler.y) * dy) / lengthSquared))
      : 0;
    const nearestX = ruler.x + dx * projection;
    const nearestY = ruler.y + dy * projection;
    return Math.hypot(sourceX - nearestX, sourceY - nearestY) <= tolerance;
  }

  function fit() {
    fitScale = Math.min(viewport.clientWidth / imageWidth(), viewport.clientHeight / imageHeight());
    scale = fitScale;
    offsetX = (viewport.clientWidth - imageWidth() * scale) / 2;
    offsetY = (viewport.clientHeight - imageHeight() * scale) / 2;
    isFit = true;
    scheduleRender();
  }

  function oneToOne() {
    fitScale = Math.min(viewport.clientWidth / imageWidth(), viewport.clientHeight / imageHeight());
    scale = 1;
    offsetX = (viewport.clientWidth - imageWidth()) / 2;
    offsetY = (viewport.clientHeight - imageHeight()) / 2;
    isFit = false;
    scheduleRender();
  }

  function clampView() {
    const width = viewport.clientWidth;
    const height = viewport.clientHeight;
    const scaledWidth = imageWidth() * scale;
    const scaledHeight = imageHeight() * scale;
    offsetX = scaledWidth <= width ? (width - scaledWidth) / 2 : Math.max(width - scaledWidth, Math.min(0, offsetX));
    offsetY = scaledHeight <= height ? (height - scaledHeight) / 2 : Math.max(height - scaledHeight, Math.min(0, offsetY));
  }

  function zoom(nextScale, clientX = null, clientY = null) {
    const rect = viewport.getBoundingClientRect();
    const pointX = clientX == null ? rect.width / 2 : clientX - rect.left;
    const pointY = clientY == null ? rect.height / 2 : clientY - rect.top;
    const sourceX = (pointX - offsetX) / scale;
    const sourceY = (pointY - offsetY) / scale;
    fitScale = Math.min(viewport.clientWidth / imageWidth(), viewport.clientHeight / imageHeight());
    scale = Math.max(fitScale / 2, Math.min(8, nextScale));
    offsetX = pointX - sourceX * scale;
    offsetY = pointY - sourceY * scale;
    isFit = false;
    clampView();
    scheduleRender();
  }

  function storageKey(segmentId) {
    return `scroll-label-studio:${manifest?.project_id}:draft:${manifest?.label_set_id || 'unversioned'}:${segmentId}`;
  }

  function emptyAnnotation(segment) {
    return {
      schema_version: 2,
      segment_id: segment.id,
      source_shape_hw: [segment.source_height, segment.source_width],
      review_shape_hw: segment.review_shape_hw,
      coordinate_space: 'source_pixels',
      label_semantics: {
        ink: 255,
        supervision: 255,
        unknown: 'ignored',
        layer_order: ['supervision', 'ink'],
        editing: 'draw and erase affect only the selected layer',
      },
      strokes: [],
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
    };
  }

  function normalizeAnnotation(value, segment) {
    if (!value) return emptyAnnotation(segment);
    if (value.schema_version !== 2 || value.segment_id !== segment.id || !Array.isArray(value.strokes)) {
      throw new Error(`Invalid trusted-label annotation for ${segment.id}`);
    }
    if (Number(value.source_shape_hw?.[0]) !== segment.source_height || Number(value.source_shape_hw?.[1]) !== segment.source_width) {
      throw new Error(`Annotation source shape does not match ${segment.id}`);
    }
    const modes = ['ink', 'background', 'erase', 'ink_draw', 'ink_erase', 'supervision_draw', 'supervision_erase', 'verified_background_draw', 'verified_background_erase', 'supervision_rect_draw', 'supervision_rect_erase', 'unknown_erase'];
    if (!value.strokes.every(stroke => modes.includes(stroke.mode) && Number(stroke.width) > 0 && Array.isArray(stroke.points) && stroke.points.length)) {
      throw new Error(`Invalid annotation stroke for ${segment.id}`);
    }
    return value;
  }

  function updateLabelsMenuSummary() {
    const action = tool === 'pan' ? 'Pan' : tool === 'square' ? 'Select review square'
      : tool === 'unknown' ? 'Unknown · clear all layers' : `${layerNames[activeLayer]} · ${tool}`;
    $('labels-menu-summary').textContent = `${action} · ${dirty() ? 'unsaved' : 'autosave'}`;
  }

  function setSaveStatus(message, className = '') {
    $('save-status').textContent = message;
    $('save-status').className = `save-status ${className}`.trim();
    updateLabelsMenuSummary();
  }

  function storeDraft() {
    if (!annotation) return;
    try { localStorage.setItem(storageKey(annotation.segment_id), JSON.stringify({annotation, base_sha256: serverAnnotationSha})); } catch (_) {}
  }

  async function loadAnnotation(segment) {
    const requestId = ++annotationRequest;
    annotation = null;
    setSaveStatus('Loading labels…');
    scheduleRender();
    let value = null;
    const response = await fetch(`/api/review-labels/${segment.id}`, {cache: 'no-store'});
    if (response.ok) {
      value = await response.json();
      serverAnnotationSha = response.headers.get('X-Annotation-SHA256') || response.headers.get('ETag')?.replaceAll('"', '') || null;
    }
    else if (response.status === 404) serverAnnotationSha = null;
    else if (response.status !== 404) throw new Error(`Could not load labels (${response.status})`);
    if (requestId !== annotationRequest) return;
    const serverAnnotation = normalizeAnnotation(value, segment);
    let recoveredDraft = null;
    try {
      const stored = localStorage.getItem(storageKey(segment.id));
      if (stored) {
        const draft = JSON.parse(stored);
        const candidate = normalizeAnnotation(draft.annotation, segment);
        if (draft.base_sha256 !== serverAnnotationSha) {
          if ((Date.parse(candidate.updated_at || '') || 0) > (Date.parse(serverAnnotation.updated_at || '') || 0)) {
            recoveryDraft = candidate;
            $('draft-recovery').hidden = false;
            throw new Error('A local draft was edited against another revision. Download it for review or discard it to load saved labels.');
          }
        }
        const candidateTime = Date.parse(candidate.updated_at || '') || 0;
        const serverTime = Date.parse(serverAnnotation.updated_at || '') || 0;
        if (candidateTime > serverTime && draft.base_sha256 === serverAnnotationSha) recoveredDraft = candidate;
      }
    } catch (error) {
      if (error.message.includes('another revision')) throw error;
      localStorage.removeItem(storageKey(segment.id));
    }
    annotation = recoveredDraft || serverAnnotation;
    redoStack = [];
    sessionFloor = serverAnnotation.strokes.length;
    editRevision = recoveredDraft ? 1 : 0;
    savedRevision = 0;
    saving = false;
    storeDraft();
    setSaveStatus(recoveredDraft ? 'Recovered local draft · autosaving…' : 'Loaded · autosave on', recoveredDraft ? 'dirty' : 'saved');
    updateLabelStatus();
    updateEditButtons();
    scheduleRender();
    if (recoveredDraft) saveTimer = setTimeout(() => { void persistAnnotation(); }, 420);
  }

  function updateLabelStatus() {
    const total = annotation?.strokes.length || 0;
    const added = Math.max(0, total - sessionFloor);
    $('label-status').textContent = `${total.toLocaleString()} strokes · ${added.toLocaleString()} added this session`;
  }

  function updateEditButtons() {
    $('undo').disabled = !annotation || annotation.strokes.length <= sessionFloor;
    $('redo').disabled = !redoStack.length;
    $('save-labels').disabled = !annotation || saving || !dirty();
    $('export-background').disabled = !annotation || saving || !annotation.strokes.some(s => s.mode.startsWith('verified_background_'));
    $('export-masks').disabled = !annotation || saving || !annotation.strokes.some(s => !s.mode.startsWith('verified_background_'));
  }

  function markChanged() {
    if (!annotation) return;
    annotation.updated_at = new Date().toISOString();
    editRevision += 1;
    trainingCheck = null;
    $('training-status').textContent = 'Labels changed. Check training tiles to refresh the count.';
    storeDraft();
    setSaveStatus('Unsaved changes…', 'dirty');
    updateLabelStatus();
    updateEditButtons();
    clearTimeout(saveTimer);
    saveTimer = setTimeout(() => { void persistAnnotation(); }, 420);
  }

  async function persistAnnotation(force = false) {
    clearTimeout(saveTimer);
    if (!annotation || (!force && !dirty())) return null;
    const segmentId = annotation.segment_id;
    const revision = editRevision;
    const payload = JSON.stringify(annotation);
    saving = true;
    setSaveStatus('Saving…', 'dirty');
    updateEditButtons();
    const operation = savePromise.then(async () => {
      const headers = {
        'Content-Type': 'application/json',
        'X-Label-Set-ID': manifest.label_set_id,
      };
      if (serverAnnotationSha) headers['If-Match'] = `"${serverAnnotationSha}"`;
      else headers['If-None-Match'] = '*';
      const response = await fetch(`/api/review-labels/${segmentId}`, {
        method: 'PUT',
        headers,
        body: payload,
      });
      const result = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(result.error || response.statusText);
      serverAnnotationSha = result.annotation_sha256 || response.headers.get('X-Annotation-SHA256') || serverAnnotationSha;
      return result;
    });
    savePromise = operation.catch(() => null);
    try {
      const result = await operation;
      if (annotation?.segment_id === segmentId) {
        savedRevision = Math.max(savedRevision, revision);
        storeDraft();
        recoveryDraft = null;
        $('draft-recovery').hidden = true;
        setSaveStatus(
          dirty() ? 'Newer changes pending…' : `Saved ${new Date().toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'})}`,
          dirty() ? 'dirty' : 'saved',
        );
      }
      return result;
    } catch (error) {
      if (annotation?.segment_id === segmentId) {
        setSaveStatus(`Save failed: ${error.message}`, 'error');
        recoveryDraft = annotation;
        $('draft-recovery').hidden = false;
      }
      throw error;
    } finally {
      if (annotation?.segment_id === segmentId) {
        saving = false;
        updateEditButtons();
      }
    }
  }

  async function exportMasks({rethrow = false, reason = 'manual'} = {}) {
    if (!annotation?.strokes.length) return null;
    const segmentId = annotation.segment_id;
    const status = $('export-status');
    status.textContent = reason === 'navigation'
      ? `Saving ${segmentId} before leaving…`
      : `Saving ${segmentId} ink + supervision…`;
    try {
      const saved = await persistAnnotation(true);
      status.textContent = `Rasterizing native ${segmentId} ROI masks…`;
      const response = await fetch(`/api/labels/${segmentId}/export`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Label-Set-ID': manifest.label_set_id,
        },
        body: JSON.stringify({annotation_sha256: saved.annotation_sha256}),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || response.statusText);
      status.textContent = `Exported ${segmentId} · ${result.crops} crops · ${result.eligible_tiles} complete tiles · ${result.conflict_pixels} conflicts`;
      return result;
    } catch (error) {
      status.textContent = `${segmentId} export failed: ${error.message}`;
      if (rethrow) throw error;
      return null;
    }
  }

  async function persistBeforeSegmentChange() {
    if (!annotation) return;
    // Navigation depends only on preserving the editable annotation. Raster
    // export is a separate, explicit training-preparation action and must not
    // trap the editor on a segment when optional provenance is unavailable.
    if (dirty()) {
      await persistAnnotation(true);
    }
  }

  function undo() {
    if (!annotation || annotation.strokes.length <= sessionFloor) return;
    redoStack.push(annotation.strokes.pop());
    markChanged();
    updateEditButtons();
    scheduleRender();
  }

  function redo() {
    if (!annotation || !redoStack.length) return;
    annotation.strokes.push(redoStack.pop());
    markChanged();
    updateEditButtons();
    scheduleRender();
  }

  function updateSquareButtons() {
    for (const name of ['square-focus', 'square-complete', 'square-clear']) $(name).disabled = !selectedSquare || !annotation;
  }

  function selectSquare(point) {
    const size = Number($('square-size').value);
    const minX = Math.ceil(Math.max(0, -currentCrop.x)/48)*48;
    const minY = Math.ceil(Math.max(0, -currentCrop.y)/48)*48;
    const maxX = Math.floor((Math.min(imageWidth(), current.source_width-currentCrop.x)-size)/48)*48;
    const maxY = Math.floor((Math.min(imageHeight(), current.source_height-currentCrop.y)-size)/48)*48;
    if (minX > maxX || minY > maxY) {
      $('training-status').textContent = 'This square is larger than the in-canvas region. Choose a smaller size.';
      return;
    }
    const x = currentCrop.x + Math.max(minX, Math.min(maxX, Math.round((point[0]-currentCrop.x-size/2)/48)*48));
    const y = currentCrop.y + Math.max(minY, Math.min(maxY, Math.round((point[1]-currentCrop.y-size/2)/48)*48));
    selectedSquare = {x, y, size};
    updateSquareButtons();
    $('training-status').textContent = `${size} × ${size} square at source (${x}, ${y}). Trace every ink stroke, then complete. Selection alone adds no labels.`;
    setActiveLayer('ink');
    setTool('draw');
    scheduleRender();
  }

  function focusSquare() {
    if (!selectedSquare) return;
    const {x, y, size} = selectedSquare;
    scale = Math.min(viewport.clientWidth, viewport.clientHeight)*.8/size;
    offsetX = viewport.clientWidth/2 - (x-currentCrop.x+size/2)*scale;
    offsetY = viewport.clientHeight/2 - (y-currentCrop.y+size/2)*scale;
    isFit = false;
    clampView();
    scheduleRender();
  }

  function completeSquare(complete) {
    if (!annotation || !selectedSquare || activeStroke) return;
    const {x, y, size} = selectedSquare;
    annotation.strokes.push({id: globalThis.crypto.randomUUID(),
      mode: complete ? 'supervision_rect_draw' : 'supervision_rect_erase', width: size, points: [[x, y]]});
    redoStack = [];
    markChanged();
    $('training-status').textContent = complete
      ? 'Square completed: non-ink pixels are trusted background. Check training tiles for supported coverage and conflicts.'
      : 'Square supervision cleared. Explicit ink/background labels remain; use Unknown brush to remove all labels locally.';
    scheduleRender();
  }

  async function checkTraining() {
    if (!annotation || activeStroke) return;
    const sid = current.id, cid = currentCrop.id, revision = editRevision;
    $('check-training').disabled = true;
    $('training-status').textContent = 'Saving and checking complete 64 × 64 training tiles…';
    try {
      const saved = await persistAnnotation(true);
      const response = await fetch(`/api/labels/${sid}/readiness`, {method: 'POST',
        headers: {'Content-Type': 'application/json', 'X-Label-Set-ID': manifest.label_set_id},
        body: JSON.stringify({annotation_sha256: saved.annotation_sha256, crop_id: cid})});
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || response.statusText);
      if (current.id !== sid || currentCrop.id !== cid || editRevision !== revision) return;
      trainingCheck = result;
      $('training-status').textContent = `${result.eligible_tiles.toLocaleString()} eligible tiles here (${result.ink_tiles} with ink, ${result.background_only_tiles} background-only) · ${result.ink_pixels.toLocaleString()} ink + ${result.background_pixels.toLocaleString()} background pixels · ${result.conflict_pixels.toLocaleString()} conflicts. Green outlines show eligible tiles.`;
      scheduleRender();
    } catch (error) {
      $('training-status').textContent = `Training check failed: ${error.message}`;
    } finally { $('check-training').disabled = false; }
  }

  function drawTrainingSquares() {
    context.save();
    context.globalAlpha = 1;
    context.lineWidth = 1;
    context.strokeStyle = '#65ef9666';
    for (const [x, y] of trainingCheck?.eligible_xy || []) {
      const dx = offsetX+x*scale, dy = offsetY+y*scale, side = 64*scale;
      if (dx+side >= 0 && dy+side >= 0 && dx < viewport.clientWidth && dy < viewport.clientHeight) context.strokeRect(dx, dy, side, side);
    }
    if (selectedSquare) {
      const {x, y, size} = selectedSquare;
      context.lineWidth = 2;
      context.strokeStyle = '#ffd84d';
      context.setLineDash([8, 4]);
      context.strokeRect(offsetX+(x-currentCrop.x)*scale, offsetY+(y-currentCrop.y)*scale, size*scale, size*scale);
    }
    context.restore();
  }

  function cyclePrediction(direction) {
    const families = installedPredictionFamilies().filter(f => predictionAvailable(f.id));
    if (!families.length) return;
    const active = families.findIndex(f => predictionVisible(f.id));
    const index = active < 0 ? (direction > 0 ? 0 : families.length-1) : (active+direction+families.length)%families.length;
    for (const [fid, state] of predictionState) state.checkbox.checked = fid === families[index].id;
    updateOverlayTag();
  }

  function setActiveLayer(next) {
    if (!['ink', 'supervision', 'verified_background'].includes(next)) return;
    activeLayer = next;
    for (const layer of ['ink', 'supervision', 'verified_background']) {
      const active = layer === next;
      $(`${layer}-layer`).setAttribute('aria-pressed', String(active));
      $(`${layer}-layer-row`).classList.toggle('active', active);
    }
    updateBrushSizeControl();
    updateLabelsMenuSummary();
    scheduleRender();
  }

  function toggleLabelsVisibility() {
    const next = !Object.keys(layerNames).some(layer => $(`show-${layer}`).checked);
    $('show-ink').checked = next;
    $('show-supervision').checked = next;
    $('show-verified_background').checked = next;
    updateOverlayTag();
  }

  function setTool(next) {
    tool = next;
    for (const name of ['draw', 'erase', 'pan', 'square', 'unknown']) {
      const button = $(`${name}-tool`);
      const active = name === next;
      button.classList.toggle('active', active);
      button.setAttribute('aria-pressed', String(active));
    }
    viewport.classList.toggle('pan-mode', next === 'pan');
    viewport.classList.toggle('draw-mode', next !== 'pan');
    if (next === 'pan' || next === 'square') brushCursor.hidden = true;
    updateLabelsMenuSummary();
  }

  function sourcePointFromEvent(event) {
    if (!currentCrop) return null;
    const rect = viewport.getBoundingClientRect();
    const localX = (event.clientX - rect.left - offsetX) / scale;
    const localY = (event.clientY - rect.top - offsetY) / scale;
    if (localX < 0 || localY < 0 || localX >= imageWidth() || localY >= imageHeight()) return null;
    const sourceX = currentCrop.x + localX;
    const sourceY = currentCrop.y + localY;
    if (
      sourceX < 0 || sourceY < 0
      || sourceX >= current.source_width || sourceY >= current.source_height
    ) return null;
    return [sourceX, sourceY];
  }

  function updateBrushCursor(event) {
    if (tool === 'pan' || tool === 'square' || spaceHeld || dragging?.kind === 'pan' || dragging?.kind === 'ruler') {
      brushCursor.hidden = true;
      return;
    }
    const point = sourcePointFromEvent(event);
    if (!point) { brushCursor.hidden = true; return; }
    const rect = viewport.getBoundingClientRect();
    const size = Math.max(3, Number($('brush-size').value) * scale);
    brushCursor.style.left = `${event.clientX - rect.left}px`;
    brushCursor.style.top = `${event.clientY - rect.top}px`;
    brushCursor.style.width = `${size}px`;
    brushCursor.style.height = `${size}px`;
    brushCursor.style.borderColor = tool === 'erase' ? '#ffffff' : activeLayer === 'verified_background' ? '#65ef96' : activeLayer === 'supervision' ? '#22d3ee' : '#ff493d';
    brushCursor.hidden = false;
  }

  function beginPointer(event) {
    if (event.target.closest('.viewer-toolbar') || ![0, 1].includes(event.button)) return;
    event.preventDefault();
    viewport.focus({preventScroll: true});
    activePointerId = event.pointerId;
    viewport.setPointerCapture(event.pointerId);
    if (tool !== 'square' && rulerHitTest(event.clientX, event.clientY)) {
      dragging = {kind: 'ruler', clientX: event.clientX, clientY: event.clientY, x: ruler.x, y: ruler.y};
      viewport.classList.add('ruler-moving');
      brushCursor.hidden = true;
      return;
    }
    if (event.button === 1 || spaceHeld || tool === 'pan') {
      dragging = {kind: 'pan', clientX: event.clientX, clientY: event.clientY, x: offsetX, y: offsetY};
      viewport.classList.add('panning');
      brushCursor.hidden = true;
      return;
    }
    const point = sourcePointFromEvent(event);
    if (!point || !annotation) return;
    if (tool === 'square') {
      selectSquare(point);
      return;
    }
    activeStroke = {
      id: globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(16).slice(2)}`,
      mode: tool === 'unknown' ? 'unknown_erase' : `${activeLayer}_${tool}`,
      width: Number($('brush-size').value),
      points: [point],
    };
    annotation.strokes.push(activeStroke);
    redoStack = [];
    dragging = {kind: 'draw'};
    updateEditButtons();
    scheduleRender();
  }

  function movePointer(event) {
    updateBrushCursor(event);
    if (event.pointerId !== activePointerId || !dragging) return;
    if (dragging.kind === 'pan') {
      offsetX = dragging.x + event.clientX - dragging.clientX;
      offsetY = dragging.y + event.clientY - dragging.clientY;
      isFit = false;
      clampView();
      scheduleRender();
    } else if (dragging.kind === 'ruler') {
      ruler.x = dragging.x + (event.clientX - dragging.clientX) / scale;
      ruler.y = dragging.y + (event.clientY - dragging.clientY) / scale;
      clampRuler();
      scheduleRender();
    } else if (dragging.kind === 'draw' && activeStroke) {
      const point = sourcePointFromEvent(event);
      if (!point) return;
      const last = activeStroke.points[activeStroke.points.length - 1];
      if (Math.hypot(point[0] - last[0], point[1] - last[1]) < Math.max(1, activeStroke.width * .16)) return;
      activeStroke.points.push(point);
      scheduleRender();
    }
  }

  function endPointer(event) {
    if (event.pointerId !== activePointerId) return;
    if (viewport.hasPointerCapture(event.pointerId)) viewport.releasePointerCapture(event.pointerId);
    if (dragging?.kind === 'draw' && activeStroke) markChanged();
    dragging = null;
    activePointerId = null;
    activeStroke = null;
    viewport.classList.remove('panning', 'ruler-moving');
    scheduleRender();
    updateBrushCursor(event);
  }

  function initializePredictionControls() {
    const list = $('prediction-family-list');
    list.replaceChildren();
    const requestedPrediction = (new URLSearchParams(location.search).get('prediction') || new URLSearchParams(location.search).get('model'));
    const families = installedPredictionFamilies();
    const currentFamily = families.find(family => family.id === (requestedPrediction || manifest.preferred_prediction) && family.available)
      || families.find(family => family.available);
    for (const [familyIndex, family] of installedPredictionFamilies().entries()) {
      const row = document.createElement('div');
      row.className = 'prediction-family-row';
      row.dataset.familyId = family.id;

      const heading = document.createElement('div');
      heading.className = 'prediction-family-heading';
      const toggleLabel = document.createElement('label');
      toggleLabel.className = 'visibility-toggle';
      const checkbox = document.createElement('input');
      checkbox.type = 'checkbox';
      checkbox.checked = family.id === currentFamily?.id;
      checkbox.setAttribute('aria-label', `Show ${family.label || family.id}`);
      const shortcut = document.createElement('kbd');
      shortcut.textContent = family.shortcut || '';
      shortcut.hidden = !family.shortcut;
      const name = document.createElement('span');
      name.className = 'prediction-family-name';
      name.textContent = family.label || family.id;
      const status = document.createElement('span');
      status.className = 'prediction-family-status';
      toggleLabel.append(checkbox, shortcut, name);
      heading.append(toggleLabel, status);

      const controls = document.createElement('div');
      controls.className = 'prediction-family-controls';
      const createRange = (labelText, minimum, maximum, value) => {
        const label = document.createElement('label');
        label.className = 'range-row';
        label.append(document.createTextNode(labelText));
        const output = document.createElement('output');
        output.textContent = `${value}%`;
        const input = document.createElement('input');
        input.type = 'range';
        input.min = String(minimum);
        input.max = String(maximum);
        input.value = String(value);
        input.setAttribute('aria-label', `${family.label || family.id} ${labelText.toLowerCase()}`);
        label.append(output, input);
        return {label, output, input};
      };
      const opacity = createRange('Opacity', 0, 100, Math.round(100 * Number(new URLSearchParams(location.search).get('opacity') || .48)));
      const threshold = createRange('Floor', 0, 95, 5);
      controls.append(opacity.label);
      row.append(heading, controls);
      list.append(row);

      const state = {
        family,
        row,
        checkbox,
        status,
        opacity: opacity.input,
        thresholdInput: threshold.input,
        threshold: 5,
        timer: 0,
      };
      predictionState.set(family.id, state);
      checkbox.addEventListener('change', updateOverlayTag);
      opacity.input.addEventListener('input', event => {
        opacity.output.textContent = `${event.target.value}%`;
        scheduleRender();
      });
      threshold.input.addEventListener('input', event => {
        threshold.output.textContent = `${event.target.value}%`;
        clearTimeout(state.timer);
        state.timer = setTimeout(() => {
          state.threshold = Number(event.target.value);
          scheduleRender();
        }, 180);
      });
    }
  }

  function updatePredictionControls() {
    const probability = predictionModeSelect.value === 'probability';
    for (const [familyId, state] of predictionState) {
      const available = predictionAvailable(familyId);
      state.checkbox.disabled = !available;
      state.opacity.disabled = !available || probability || predictionModeSelect.value === 'raw';
      state.thresholdInput.disabled = !available || probability;
      state.row.classList.toggle('unavailable', !available);
      const coverage = `${state.family.ready_crop_count}/${state.family.crop_count} CROPS`;
      state.status.textContent = available ? `READY HERE · ${coverage}` : `UNAVAILABLE HERE · ${coverage}`;
    }
    if (![...predictionState.keys()].some(familyId => predictionVisible(familyId))) {
      const fallback = installedPredictionFamilies().find(family => predictionAvailable(family.id));
      if (fallback) predictionState.get(fallback.id).checkbox.checked = true;
    }
    updateOverlayTag();
  }

  function selectPredictionShortcut(shortcut) {
    const families = installedPredictionFamilies();
    const family = families.find(item => item.shortcut === shortcut);
    const selected = family ? predictionState.get(family.id) : null;
    if (!selected || selected.checkbox.disabled) return;
    const checked = families.filter(item => predictionState.get(item.id)?.checkbox.checked);
    const turnOff = selected.checkbox.checked && checked.length === 1;
    for (const item of families) predictionState.get(item.id).checkbox.checked = false;
    if (!turnOff) selected.checkbox.checked = true;
    updateOverlayTag();
  }

  function setCrop(index, resetView = true) {
    const clamped = Math.max(0, Math.min(current.crops.length - 1, index));
    cropSelect.selectedIndex = clamped;
    if (currentCrop !== current.crops[clamped]) {
      selectedSquare = null;
      trainingCheck = null;
      updateSquareButtons();
      trimCache(rawCache, 0);
      trimCache(predictionCache, 0);
      trimCache(archiveCache, 0);
    }
    currentCrop = current.crops[clamped];
    $('crop-count').textContent = `${clamped + 1} / ${current.crops.length}`;
    $('status-crop-name').textContent = `Region ${clamped + 1}`;
    $('region-menu-summary').textContent = `${current.id} · Region ${clamped + 1}/${current.crops.length}`;
    $('previous-region').disabled = clamped === 0;
    $('next-region').disabled = clamped === current.crops.length - 1;
    $('crop-source').innerHTML = `source <code>x ${currentCrop.x.toLocaleString()}–${(currentCrop.x + currentCrop.width - 1).toLocaleString()} · y ${currentCrop.y.toLocaleString()}–${(currentCrop.y + currentCrop.height - 1).toLocaleString()}</code>`;
    $('crop-area').textContent = `${formatArea(currentCrop.papyrus_area_cm2)} cm² papyrus · ${formatCoverage(currentCrop.coverage_fraction)}% of ${formatArea(currentCrop.rectangular_crop_area_cm2)} cm² crop`;
    $('resolution-status').textContent = `${currentCrop.width.toLocaleString()} × ${currentCrop.height.toLocaleString()} NATIVE · NO RESAMPLING`;
    const query = new URLSearchParams(location.search);
    query.set('segment', current.id);
    query.set('crop', currentCrop.id);
    history.replaceState(null, '', `${location.pathname}?${query}`);
    resetRuler();
    updatePredictionControls();
    updateArchiveControls();
    if (flickerState.running) {
      flickerState.ready = false;
      flickerState.layer = compositeSelection.start;
      primeFlickerSequence();
      scheduleFlicker();
    }
    resetView ? requestAnimationFrame(fit) : scheduleRender();
  }

  async function setSegment(index, requestedCrop = null) {
    const clamped = Math.max(0, Math.min(segments.length - 1, index));
    const previousIndex = current ? segments.findIndex(segment => segment.id === current.id) : -1;
    if (previousIndex === clamped && !requestedCrop) {
      segmentSelect.selectedIndex = clamped;
      return;
    }
    segmentSelect.disabled = true;
    cropSelect.disabled = true;
    try {
      await persistBeforeSegmentChange();
      segmentSelect.selectedIndex = clamped;
      current = segments[clamped];
      $('segment-count').textContent = `${clamped + 1} / ${segments.length}`;
      $('segment-name').textContent = current.id;
      cropSelect.innerHTML = current.crops.map((crop, cropIndex) =>
        `<option value="${crop.id}">Region ${cropIndex + 1} · ${formatArea(crop.papyrus_area_cm2)} cm² papyrus${crop.raw_available ? '' : ' · preparing'}</option>`
      ).join('');
      let cropIndex = requestedCrop ? current.crops.findIndex(crop => crop.id === requestedCrop) : 0;
      if (cropIndex < 0) cropIndex = 0;
      const lastLayer = current.layer_names.length - 1;
      for (const slider of [startSlider, endSlider]) slider.max = String(lastLayer);
      const defaults = current.default_composite || manifest.default_composite || {start: 6, end: 9, method: 'max'};
      startSlider.value = String(Math.min(defaults.start, lastLayer));
      endSlider.value = String(Math.min(defaults.end, lastLayer));
      methodSelect.value = defaults.method;
      compositeSelection = {start: Number(startSlider.value), end: Number(endSlider.value), method: methodSelect.value};
      updateSliceRange();
      await loadAnnotation(current);
      setCrop(cropIndex);
    } catch (error) {
      if (previousIndex >= 0) segmentSelect.selectedIndex = previousIndex;
      setSaveStatus(`Stayed on ${current?.id || 'current segment'} · ${error.message}`, 'error');
      throw error;
    } finally {
      segmentSelect.disabled = false;
      cropSelect.disabled = false;
    }
  }

  async function start() {
    const response = await fetch('/api/labeling-crops/manifest', {cache: 'no-store'});
    if (!response.ok) throw new Error(`Workspace manifest unavailable (${response.status}).`);
    manifest = await response.json();
    $('training-bar').hidden = manifest.training_pipeline?.id !== 'v8in';
    orderedPredictionFamilies = null;
    if (manifest.native_xy_preserved !== true || manifest.resampling !== 'none') {
      throw new Error('The server did not guarantee native source coordinates.');
    }
    $('project-title').textContent = `${manifest.title} · ${manifest.label_set_id}`;
    document.title = `${manifest.title} · Scroll Label Studio`;
    $('archive-label-name').textContent = manifest.reference_label_name || 'Reference labels';
    if (!manifest.label_set_id) throw new Error('The server did not identify the active label set.');
    loadLayerBrushSizes();
    segments = manifest.segments;
    if (!segments.length) throw new Error('No editable crop plans were found.');
    archiveRecords = manifest.reference_labels || [];
    archiveAvailable = archiveRecords.length > 0;
    $('resolution-status').textContent = 'NATIVE SOURCE PIXELS · NO RESAMPLING';
    $('ruler-calibration').textContent = `${manifest.microns_per_pixel.toFixed(2)} µm/px`;
    segmentSelect.innerHTML = segments.map(segment => `<option value="${segment.id}">${segment.id} · ${segment.crop_count} ${segment.crop_count === 1 ? 'crop' : 'crops'}</option>`).join('');
    const styleQuery = new URLSearchParams(location.search);
    if (['overlay','probability','raw'].includes(styleQuery.get('mode'))) predictionModeSelect.value = styleQuery.get('mode');
    if (['model','unit'].includes(styleQuery.get('range'))) $('prediction-range').value = styleQuery.get('range');
    if (styleQuery.has('ct')) $('ct-window').value = styleQuery.get('ct');
    $('ct-window-value').textContent = $('ct-window').value;
    initializePredictionControls();
    updatePredictionViewMode();
    const query = new URLSearchParams(location.search);
    let index = segments.findIndex(segment => segment.id === query.get('segment'));
    if (index < 0) index = 0;
    await setSegment(index, query.get('crop')?.replace(/\?+$/, ''));
    setActiveLayer('ink');
    setTool('draw');
  }

  $('export-native').addEventListener('click', exportNative);
  $('prediction-range').addEventListener('change', scheduleRender);
  $('ct-window').addEventListener('input', () => { $('ct-window-value').textContent = $('ct-window').value; scheduleRender(); });

  $('download-draft').addEventListener('click', () => {
    const draft = annotation || recoveryDraft;
    if (!draft) return;
    const blob = new Blob([JSON.stringify(draft, null, 2)], {type: 'application/json'});
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${manifest.project_id}-${manifest.label_set_id}-${draft.segment_id}-draft.json`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  $('discard-draft').addEventListener('click', () => {
    const draft = annotation || recoveryDraft;
    if (!draft || !confirm('Discard this browser draft and reload the saved labels? Download it first if you need to keep these edits.')) return;
    localStorage.removeItem(storageKey(draft.segment_id));
    editRevision = savedRevision;
    annotation = null;
    recoveryDraft = null;
    location.reload();
  });

  $('previous-region').addEventListener('click', () => setCrop(cropSelect.selectedIndex - 1));
  $('next-region').addEventListener('click', () => setCrop(cropSelect.selectedIndex + 1));
  segmentSelect.addEventListener('change', () => { void setSegment(segmentSelect.selectedIndex).catch(() => {}); });
  cropSelect.addEventListener('change', () => setCrop(cropSelect.selectedIndex));
  methodSelect.addEventListener('change', () => updateSliceRange());
  startSlider.addEventListener('input', () => updateSliceRange('start'));
  endSlider.addEventListener('input', () => updateSliceRange('end'));
  $('toggle-slice-flicker').addEventListener('click', toggleFlicker);
  $('flicker-speed').addEventListener('input', event => {
    flickerState.rate = Number(event.target.value);
    $('flicker-speed-value').textContent = `${flickerState.rate.toFixed(1)} Hz`;
    if (flickerState.running) scheduleFlicker();
  });

  $('crackle-preset').addEventListener('change', event => applyVisualPreset(event.target.value));
  for (const id of ['raw-brightness', 'raw-contrast', 'edge-amount', 'edge-radius']) {
    $(id).addEventListener('input', () => updateVisualOutputs(true));
  }
  $('raw-invert').addEventListener('change', () => updateVisualOutputs(true));
  function setOriginalPreview(active) {
    if (originalPreviewHeld === active) return;
    originalPreviewHeld = active;
    $('preview-original').classList.toggle('active', active);
    updateCompositeTag();
    scheduleRender();
  }
  $('preview-original').addEventListener('pointerdown', event => { event.preventDefault(); setOriginalPreview(true); });
  window.addEventListener('pointerup', () => setOriginalPreview(false));
  window.addEventListener('pointercancel', () => setOriginalPreview(false));

  const controlMenus = [...document.querySelectorAll('.control-menu')];
  function positionControlMenu(menu) {
    if (!menu.open) return;
    const summary = menu.querySelector('summary');
    const panel = menu.querySelector('.menu-panel');
    const summaryRect = summary.getBoundingClientRect();
    panel.style.maxHeight = '';
    panel.style.overflowY = '';
    const panelRect = panel.getBoundingClientRect();
    const edge = 12;
    const gap = 7;
    const maxLeft = Math.max(edge, window.innerWidth - panelRect.width - edge);
    const left = Math.max(edge, Math.min(summaryRect.left, maxLeft));
    const roomBelow = window.innerHeight - summaryRect.bottom - gap - edge;
    const roomAbove = summaryRect.top - gap - edge;
    const openAbove = panelRect.height > roomBelow && roomAbove > roomBelow;
    const availableHeight = Math.max(100, openAbove ? roomAbove : roomBelow);
    const top = openAbove
      ? Math.max(edge, summaryRect.top - gap - Math.min(panelRect.height, availableHeight))
      : summaryRect.bottom + gap;
    panel.style.left = `${left}px`;
    panel.style.right = 'auto';
    panel.style.top = `${top}px`;
    panel.style.maxHeight = `${availableHeight}px`;
    panel.style.overflowY = panelRect.height > availableHeight ? 'auto' : 'visible';
  }

  for (const menu of controlMenus) {
    menu.querySelector('summary').addEventListener('click', event => {
      event.preventDefault();
      const shouldOpen = !menu.open;
      for (const other of controlMenus) if (other !== menu) other.open = false;
      if (!shouldOpen) {
        menu.open = false;
        return;
      }
      const panel = menu.querySelector('.menu-panel');
      panel.style.visibility = 'hidden';
      menu.open = true;
      positionControlMenu(menu);
      panel.style.visibility = '';
      requestAnimationFrame(() => positionControlMenu(menu));
    });
  }
  window.addEventListener('resize', () => {
    const openMenu = controlMenus.find(menu => menu.open);
    if (openMenu) positionControlMenu(openMenu);
  });
  document.addEventListener('pointerdown', event => {
    if (event.target.closest('.control-menu')) return;
    for (const menu of controlMenus) menu.open = false;
  });

  $('draw-tool').addEventListener('click', () => setTool('draw'));
  $('erase-tool').addEventListener('click', () => setTool('erase'));
  $('pan-tool').addEventListener('click', () => setTool('pan'));
  $('square-tool').addEventListener('click', () => setTool('square'));
  $('unknown-tool').addEventListener('click', () => setTool('unknown'));
  $('square-focus').addEventListener('click', focusSquare);
  $('square-complete').addEventListener('click', () => completeSquare(true));
  $('square-clear').addEventListener('click', () => completeSquare(false));
  $('check-training').addEventListener('click', () => { void checkTraining(); });
  $('square-size').addEventListener('change', () => { selectedSquare = null; updateSquareButtons(); setTool('square'); scheduleRender(); });
  $('ink-layer').addEventListener('click', () => setActiveLayer('ink'));
  $('verified_background-layer').addEventListener('click', () => { setActiveLayer('verified_background'); setTool('draw'); });
  $('supervision-layer').addEventListener('click', () => setActiveLayer('supervision'));
  $('brush-size').addEventListener('input', event => setLayerBrushSize(event.target.value));
  $('show-archive').addEventListener('change', updateArchiveControls);
  $('archive-opacity').addEventListener('input', event => {
    $('archive-opacity-value').textContent = `${event.target.value}%`;
    scheduleRender();
  });
  for (const layer of ['ink', 'supervision', 'verified_background']) {
    $(`show-${layer}`).addEventListener('change', updateOverlayTag);
    $(`${layer}-opacity`).addEventListener('input', event => {
      $(`${layer}-opacity-value`).textContent = `${event.target.value}%`;
      scheduleRender();
    });
  }
  predictionModeSelect.addEventListener('change', updatePredictionViewMode);
  $('undo').addEventListener('click', undo);
  $('redo').addEventListener('click', redo);
  $('save-labels').addEventListener('click', () => { void persistAnnotation(true); });
  $('export-masks').addEventListener('click', () => { void exportMasks(); });
  $('export-background').addEventListener('click', async () => {
    const status = $('export-status');
    const segmentId = annotation?.segment_id;
    if (!segmentId) return;
    try {
      const saved = await persistAnnotation(true);
      status.textContent = `Exporting ${segmentId} verified background…`;
      const response = await fetch(`/api/review-labels/${segmentId}/export-background`, {
        method: 'POST', headers: {'Content-Type': 'application/json', 'X-Label-Set-ID': manifest.label_set_id},
        body: JSON.stringify({annotation_sha256: saved.annotation_sha256}),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || response.statusText);
      status.textContent = `Exported ${result.crops} native ROI background masks · ${result.pixels.toLocaleString()} verified pixels`;
    } catch (error) { status.textContent = `Background export failed: ${error.message}`; }
  });

  $('show-ruler').addEventListener('change', event => {
    $('ruler-length').disabled = !event.target.checked;
    $('ruler-angle').disabled = !event.target.checked;
    $('ruler-orientation').disabled = !event.target.checked;
    updateRulerControls();
    scheduleRender();
  });
  $('ruler-length').addEventListener('input', event => {
    const center = rulerCenter();
    ruler.lengthMm = Number(event.target.value);
    placeRulerAtCenter(center.x, center.y);
    clampRuler();
    updateRulerControls();
    scheduleRender();
  });
  $('ruler-angle').addEventListener('input', event => setRulerAngle(Number(event.target.value)));
  $('ruler-orientation').addEventListener('click', rotateRuler);

  $('zoom-out').addEventListener('click', () => zoom(scale / 1.35));
  $('zoom-in').addEventListener('click', () => zoom(scale * 1.35));
  $('zoom-fit').addEventListener('click', fit);
  $('zoom-one').addEventListener('click', oneToOne);
  viewport.addEventListener('wheel', event => { event.preventDefault(); zoom(scale * Math.exp(-event.deltaY * .0015), event.clientX, event.clientY); }, {passive: false});
  viewport.addEventListener('pointerdown', beginPointer);
  viewport.addEventListener('pointermove', movePointer);
  viewport.addEventListener('pointerup', endPointer);
  viewport.addEventListener('pointercancel', endPointer);
  viewport.addEventListener('pointerleave', () => { if (!dragging) brushCursor.hidden = true; });

  function isTypingTarget(target) {
    return target instanceof Element && target.matches('input:not([type="checkbox"]),select,textarea');
  }
  function adjustBrush(direction) {
    const input = $('brush-size');
    setLayerBrushSize(Number(input.value) + direction * Number(input.step) * 2);
  }

  window.addEventListener('keydown', event => {
    if (event.key === 'Escape') {
      for (const menu of controlMenus) menu.open = false;
      selectedSquare = null;
      updateSquareButtons();
      if (tool === 'square') setTool('draw');
      scheduleRender();
      return;
    }
    if (event.code === 'Space' && event.target instanceof Element && event.target.matches('input[type="checkbox"]')) return;
    if (isTypingTarget(event.target)) return;
    const key = event.key.toLowerCase();
    const command = event.metaKey || event.ctrlKey;
    if (event.code === 'Space') {
      event.preventDefault();
      spaceHeld = true;
      brushCursor.hidden = true;
    } else if (command && key === 'z') {
      event.preventDefault();
      event.shiftKey ? redo() : undo();
    } else if (command && key === 's') {
      event.preventDefault();
      void persistAnnotation(true);
    } else if (event.key === '\\') {
      event.preventDefault();
      setOriginalPreview(true);
    } else if (key === 'v' && !event.repeat) {
      toggleFlicker();
    } else if (!command && !event.altKey && /^Digit[0-9]$/.test(event.code)) {
      event.preventDefault();
      selectPredictionShortcut(`${event.shiftKey ? 'Shift+' : ''}${event.code.slice(-1)}`);
    } else if (!command && key === 'q') {
      setTool('square');
    } else if (!command && key === 'u') {
      setTool('unknown');
    } else if (!command && (key === ',' || key === '.')) {
      event.preventDefault();
      cyclePrediction(key === ',' ? -1 : 1);
    } else if (key === 'l') {
      event.preventDefault();
      toggleLabelsVisibility();
    } else if (key === 'i' || key === 'b') { setActiveLayer('ink'); setTool('draw'); }
    else if (key === 's' || key === 'n') { setActiveLayer('supervision'); setTool('draw'); }
    else if (key === 'g') { setActiveLayer('verified_background'); setTool('draw'); }
    else if (key === 'e') setTool('erase');
    else if (key === 'p') setTool('pan');
    else if (key === '[') adjustBrush(-1);
    else if (key === ']') adjustBrush(1);
    else if (key === 'r') rotateRuler();
    else if (key === 'f') fit();
    else if (event.key === 'ArrowLeft') setCrop(cropSelect.selectedIndex - 1);
    else if (event.key === 'ArrowRight') setCrop(cropSelect.selectedIndex + 1);
    else if (event.key === '+' || event.key === '=') zoom(scale * 1.35);
    else if (event.key === '-') zoom(scale / 1.35);
  });
  window.addEventListener('keyup', event => {
    if (event.code === 'Space') spaceHeld = false;
    if (event.key === '\\') setOriginalPreview(false);
  });
  window.addEventListener('beforeunload', event => {
    storeDraft();
    if (dirty()) { event.preventDefault(); event.returnValue = ''; }
  });
  new ResizeObserver(() => { if (currentCrop) isFit ? fit() : (clampView(), scheduleRender()); }).observe(viewport);

  start().catch(error => {
    $('loading').textContent = error.message;
    $('resolution-status').textContent = 'LABELING WORKSPACE UNAVAILABLE';
    $('asset-status').textContent = 'Start this page with python studio.py serve --project /path/to/project.';
    setSaveStatus(error.message, 'error');
  });
})();
