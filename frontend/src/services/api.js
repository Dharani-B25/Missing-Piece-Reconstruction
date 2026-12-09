const API_BASE = '/api/v1';

async function parseResponse(res) {
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { detail: text };
  }
  if (!res.ok) {
    throw new Error(data?.detail || `Request failed (${res.status})`);
  }
  return data;
}

export const damageApi = {
  async health() {
    const res = await fetch('/api/health');
    return parseResponse(res);
  },

  async listSamples() {
    const res = await fetch(`${API_BASE}/images/samples/list`);
    return parseResponse(res);
  },

  async loadSample(sampleName) {
    const res = await fetch(`${API_BASE}/images/samples/${encodeURIComponent(sampleName)}/load`, {
      method: 'POST',
    });
    return parseResponse(res);
  },

  async uploadImage(file) {
    const formData = new FormData();
    formData.append('file', file);
    const res = await fetch(`${API_BASE}/images/upload`, {
      method: 'POST',
      body: formData,
    });
    return parseResponse(res);
  },

  async detectDamage({ imageId, sensitivity = 0.55, mode = 'auto', includeTypes = null, dilationPx = 2 }) {
    const res = await fetch(`${API_BASE}/damage/detect`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        image_id: imageId,
        sensitivity,
        mode,
        include_types: includeTypes,
        dilation_px: dilationPx,
      }),
    });
    return parseResponse(res);
  },

  async generateMask({
    imageId,
    detectionId = null,
    includeTypes = null,
    canvasMaskBase64 = null,
    operation = 'replace',
    dilationPx = 0,
    closeKernelPx = 3,
  }) {
    const res = await fetch(`${API_BASE}/damage/mask`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        image_id: imageId,
        detection_id: detectionId,
        include_types: includeTypes,
        canvas_mask_base64: canvasMaskBase64,
        operation,
        dilation_px: dilationPx,
        close_kernel_px: closeKernelPx,
      }),
    });
    return parseResponse(res);
  },

  async classifySeverity({ imageId, maskBase64, detectionId = null }) {
    const res = await fetch(`${API_BASE}/damage/severity`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        image_id: imageId,
        mask_base64: maskBase64,
        detection_id: detectionId,
      }),
    });
    return parseResponse(res);
  },

  async saveMask({ imageId, maskBase64, sourceMode = 'hybrid', detectionId = null, notes = '' }) {
    const res = await fetch(`${API_BASE}/damage/masks/save`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        image_id: imageId,
        mask_base64: maskBase64,
        source_mode: sourceMode,
        detection_id: detectionId,
        notes,
      }),
    });
    return parseResponse(res);
  },

  async listSavedMasks(imageId) {
    const query = imageId ? `?image_id=${encodeURIComponent(imageId)}` : '';
    const res = await fetch(`${API_BASE}/damage/masks${query}`);
    return parseResponse(res);
  },

  async listUploadedImages() {
    const res = await fetch(`${API_BASE}/images`);
    return parseResponse(res);
  },

  async detectEdges({
    imageId,
    minThreshold = 50,
    maxThreshold = 150,
    blurKernelSize = 5,
  }) {
    const res = await fetch(`${API_BASE}/structural/edges/detect`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        image_id: imageId,
        min_threshold: minThreshold,
        max_threshold: maxThreshold,
        blur_kernel_size: blurKernelSize,
      }),
    });
    return parseResponse(res);
  },

  async listEdgeDetections(imageId) {
    const query = imageId ? `?image_id=${encodeURIComponent(imageId)}` : '';
    const res = await fetch(`${API_BASE}/structural/edges${query}`);
    return parseResponse(res);
  },
};
