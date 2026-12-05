// Layanan pemanggilan HTTP API ke backend FastAPI

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/$/, '');

async function handleJsonResponse(response) {
  let data = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }

  if (!response.ok) {
    const message =
      (data && (data.detail || data.message)) ||
      `Permintaan gagal dengan status HTTP ${response.status}`;
    throw new Error(message);
  }
  return data;
}

export async function checkApiHealth() {
  const response = await fetch(`${API_BASE_URL}/health`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
  });
  return handleJsonResponse(response);
}

export async function reloadModelStatus() {
  const response = await fetch(`${API_BASE_URL}/health/reload-model`, {
    method: 'POST',
    headers: { Accept: 'application/json' },
  });
  return handleJsonResponse(response);
}

export async function predictLeafImage(
  file,
  { method = 'mobilenet', hsvParams = null, includeStages = true } = {}
) {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('method', method);
  formData.append('include_stages', String(includeStages));
  if (hsvParams) {
    formData.append('hsv_params', JSON.stringify(hsvParams));
  }

  const response = await fetch(`${API_BASE_URL}/predict/image`, {
    method: 'POST',
    body: formData,
  });
  return handleJsonResponse(response);
}

export async function predictCameraFrame(
  { image_base64, method = 'mobilenet', hsv_params = null, include_stages = false },
  signal
) {
  const response = await fetch(`${API_BASE_URL}/predict/frame`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      image_base64,
      method,
      hsv_params,
      include_stages,
    }),
    signal,
  });
  return handleJsonResponse(response);
}
