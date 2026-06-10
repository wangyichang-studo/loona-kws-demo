const targetSampleRate = 16000;
const chunkSize = 1280;
const singleTestMs = 5000;
const rollingSeconds = 8;
const defaultBackendOrigin = "http://127.0.0.1:7860";
const resultFlashMs = 900;
const energyBarCount = 36;
const waveformSampleCount = 256;

let socket;
let statusData;
let audioContext;
let mediaStream;
let sourceNode;
let processorNode;
let pending = [];
let rollingSamples = [];
let currentTestSamples = [];
let streamStartedAt = 0;
let activeMode = "idle";
let singleTimer;
let currentThreshold = 0.3;
let maxScore = 0;
let triggerCount = 0;
let lastResult = "idle";
let audioCueContext;
let resultClearTimer;
let resultFlashId = 0;
let energyHistory = new Array(energyBarCount).fill(0);
let lastWaveformSamples = new Array(waveformSampleCount).fill(0);

const modeLabels = {
  idle: "空闲",
  single: "单次测试",
  continuous: "连续测试",
  file: "文件测试",
  hard_negative: "误唤醒",
};

const resultLabels = {
  wake_success: "成功唤醒",
  wake_miss: "漏唤醒",
  false_wake: "误唤醒",
};

const els = {
  statusLine: document.getElementById("statusLine"),
  connectBtn: document.getElementById("connectBtn"),
  singleBtn: document.getElementById("singleBtn"),
  continuousBtn: document.getElementById("continuousBtn"),
  stopBtn: document.getElementById("stopBtn"),
  fileInput: document.getElementById("fileInput"),
  scoreValue: document.getElementById("scoreValue"),
  baseScoreValue: document.getElementById("baseScoreValue"),
  shortScoreValue: document.getElementById("shortScoreValue"),
  finalScoreValue: document.getElementById("finalScoreValue"),
  scoreFill: document.getElementById("scoreFill"),
  waveformCanvas: document.getElementById("waveformCanvas"),
  waveformState: document.getElementById("waveformState"),
  energyValue: document.getElementById("energyValue"),
  energyBars: document.getElementById("energyBars"),
  triggerState: document.getElementById("triggerState"),
  thresholdState: document.getElementById("thresholdState"),
  deviceState: document.getElementById("deviceState"),
  thresholdSlider: document.getElementById("thresholdSlider"),
  thresholdInput: document.getElementById("thresholdInput"),
  micLight: document.getElementById("micLight"),
  resultLight: document.getElementById("resultLight"),
  resultText: document.getElementById("resultText"),
  dockMicState: document.getElementById("dockMicState"),
  dockWakeState: document.getElementById("dockWakeState"),
  modeState: document.getElementById("modeState"),
  recordingState: document.getElementById("recordingState"),
  autoRecordToggle: document.getElementById("autoRecordToggle"),
  saveWakeBtn: document.getElementById("saveWakeBtn"),
  saveMissBtn: document.getElementById("saveMissBtn"),
  saveFalseWakeBtn: document.getElementById("saveFalseWakeBtn"),
  eventLog: document.getElementById("eventLog"),
};

function initializeEnergyBars() {
  els.energyBars.innerHTML = "";
  for (let index = 0; index < energyBarCount; index += 1) {
    const bar = document.createElement("span");
    bar.style.height = "2px";
    els.energyBars.appendChild(bar);
  }
}

function resizeWaveformCanvas() {
  const canvas = els.waveformCanvas;
  const rect = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  const width = Math.max(1, Math.round(rect.width * ratio));
  const height = Math.max(1, Math.round(rect.height * ratio));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
}

function drawWaveform(samples = lastWaveformSamples) {
  const canvas = els.waveformCanvas;
  if (!canvas) return;
  resizeWaveformCanvas();
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  const mid = height / 2;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#f8fafb";
  ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = "#d5dde3";
  ctx.lineWidth = Math.max(1, Math.round((window.devicePixelRatio || 1) * 1));
  ctx.beginPath();
  ctx.moveTo(0, mid);
  ctx.lineTo(width, mid);
  ctx.stroke();

  const source = samples.length ? samples : [0];
  const step = Math.max(1, Math.floor(source.length / waveformSampleCount));
  const display = [];
  for (let index = 0; index < source.length; index += step) {
    display.push(Math.max(-1, Math.min(1, source[index])));
    if (display.length >= waveformSampleCount) break;
  }
  while (display.length < waveformSampleCount) display.push(0);
  lastWaveformSamples = display;

  ctx.strokeStyle = "#087f8c";
  ctx.lineWidth = Math.max(2, Math.round((window.devicePixelRatio || 1) * 2));
  ctx.beginPath();
  display.forEach((sample, index) => {
    const x = (index / Math.max(display.length - 1, 1)) * width;
    const y = mid - sample * (height * 0.42);
    if (index === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

function backendOrigin() {
  if (location.protocol === "file:") {
    return defaultBackendOrigin;
  }
  return location.origin;
}

function apiUrl(path) {
  return `${backendOrigin()}${path}`;
}

function websocketUrl(path) {
  const url = new URL(path, backendOrigin());
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  return url.toString();
}

function logEvent(text) {
  const item = document.createElement("li");
  item.textContent = `${new Date().toLocaleTimeString()}  ${text}`;
  els.eventLog.prepend(item);
  while (els.eventLog.children.length > 80) {
    els.eventLog.lastChild.remove();
  }
}

function setMode(mode) {
  activeMode = mode;
  els.modeState.textContent = `模式：${modeLabels[mode] || mode}`;
  updateDockWake();
}

function defaultResultText() {
  if (activeMode === "continuous") return "监听中";
  if (activeMode === "single") return "请说 loona";
  if (activeMode === "file") return "正在测试文件";
  return "就绪";
}

function clearResultFlash(text = defaultResultText()) {
  clearTimeout(resultClearTimer);
  els.resultLight.classList.remove("success", "fail", "pulse");
  els.resultText.textContent = text;
  updateDockWake(text);
}

function setResult(kind, text) {
  resultFlashId += 1;
  const flashId = resultFlashId;
  clearTimeout(resultClearTimer);
  els.resultLight.classList.remove("success", "fail", "pulse");
  if (kind === "success") els.resultLight.classList.add("success");
  if (kind === "fail") els.resultLight.classList.add("fail");
  els.resultText.textContent = text;
  updateDockWake(text, kind);
  lastResult = kind;
  if (kind === "success" || kind === "fail") {
    requestAnimationFrame(() => {
      if (flashId !== resultFlashId) return;
      els.resultLight.classList.add("pulse");
      setTimeout(() => els.resultLight.classList.remove("pulse"), 180);
    });
    resultClearTimer = setTimeout(() => {
      if (flashId !== resultFlashId) return;
      clearResultFlash();
    }, resultFlashMs);
  } else {
    clearResultFlash(text);
  }
}

function updateButtons() {
  const connected = socket && socket.readyState === WebSocket.OPEN;
  const running = Boolean(mediaStream);
  els.singleBtn.disabled = !connected;
  els.continuousBtn.disabled = !connected;
  els.stopBtn.disabled = !running;
  els.saveWakeBtn.disabled = currentTestSamples.length === 0 && rollingSamples.length === 0;
  els.saveMissBtn.disabled = els.saveWakeBtn.disabled;
  els.saveFalseWakeBtn.disabled = els.saveWakeBtn.disabled;
}

function updateDockMic(text = "待机", state = "idle") {
  if (!els.dockMicState) return;
  els.dockMicState.classList.remove("live", "success", "fail");
  if (state) els.dockMicState.classList.add(state);
  els.dockMicState.querySelector("em").textContent = text;
}

function updateDockWake(text = els.resultText?.textContent || defaultResultText(), state = lastResult) {
  if (!els.dockWakeState) return;
  els.dockWakeState.classList.remove("live", "success", "fail");
  if (state === "success") els.dockWakeState.classList.add("success");
  else if (state === "fail") els.dockWakeState.classList.add("fail");
  else if (activeMode !== "idle") els.dockWakeState.classList.add("live");
  els.dockWakeState.querySelector("em").textContent = text || defaultResultText();
}

function setScore(score, trigger, state = {}) {
  const baseScore = Number.isFinite(Number(state.base_score)) ? Number(state.base_score) : Number(score);
  const shortScore = Number.isFinite(Number(state.short_score)) ? Number(state.short_score) : 0;
  const finalScore = Number.isFinite(Number(state.final_score))
    ? Number(state.final_score)
    : Math.max(baseScore, shortScore, Number(score) || 0);
  const clamped = Math.max(0, Math.min(1, finalScore));
  maxScore = Math.max(maxScore, clamped);
  els.scoreValue.textContent = clamped.toFixed(3);
  els.baseScoreValue.textContent = Math.max(0, Math.min(1, baseScore)).toFixed(3);
  els.shortScoreValue.textContent = Math.max(0, Math.min(1, shortScore)).toFixed(3);
  els.finalScoreValue.textContent = clamped.toFixed(3);
  els.scoreFill.style.width = `${Math.round(clamped * 100)}%`;
  els.scoreFill.classList.toggle("hot", trigger);
  els.triggerState.textContent = trigger ? "已唤醒" : "监听中";
  updateDockWake(trigger ? "已唤醒" : defaultResultText(), trigger ? "success" : "idle");
  const guard = state.speech_context_guard;
  if (guard) {
    const baseDeviceText = els.deviceState.dataset.baseText || els.deviceState.textContent;
    const guardText = ` · 保护${Number(guard.recent_rejection_count || 0)}${guard.strict ? " 严格" : ""}`;
    els.deviceState.textContent = `${baseDeviceText}${guardText}`;
  }
  if (trigger) {
    triggerCount += 1;
    logEvent(`唤醒成功 分数=${clamped.toFixed(3)}`);
    if (activeMode === "single") {
      finishSingleTest(true);
    } else if (activeMode === "continuous" && els.autoRecordToggle.checked) {
      playCue("success");
      setResult("success", "成功");
      saveRecording("wake_success", "continuous", rollingSamples.slice());
    } else {
      playCue("success");
      setResult("success", "成功");
    }
  }
}

function setEnergyLevel(rms) {
  const normalized = Math.max(0, Math.min(1, rms * 18));
  energyHistory.push(normalized);
  energyHistory = energyHistory.slice(-energyBarCount);
  els.energyValue.textContent = rms.toFixed(3);
  Array.from(els.energyBars.children).forEach((bar, index) => {
    const height = 2 + Math.round(energyHistory[index] * 22);
    bar.style.height = `${height}px`;
    bar.classList.toggle("active", energyHistory[index] > 0.06);
    bar.classList.toggle("loud", energyHistory[index] > 0.42);
  });
}

function resetEnergyLevel() {
  energyHistory = new Array(energyBarCount).fill(0);
  setEnergyLevel(0);
}

function resetWaveform() {
  lastWaveformSamples = new Array(waveformSampleCount).fill(0);
  els.waveformState.textContent = "待机";
  drawWaveform(lastWaveformSamples);
}

function playCue(kind) {
  audioCueContext = audioCueContext || new AudioContext();
  const osc = audioCueContext.createOscillator();
  const gain = audioCueContext.createGain();
  osc.type = "sine";
  osc.frequency.value = kind === "success" ? 880 : 220;
  gain.gain.setValueAtTime(0.001, audioCueContext.currentTime);
  gain.gain.exponentialRampToValueAtTime(0.12, audioCueContext.currentTime + 0.02);
  gain.gain.exponentialRampToValueAtTime(0.001, audioCueContext.currentTime + 0.18);
  osc.connect(gain);
  gain.connect(audioCueContext.destination);
  osc.start();
  osc.stop(audioCueContext.currentTime + 0.2);
}

function setMicLevel(samples) {
  let sum = 0;
  for (const sample of samples) sum += sample * sample;
  const rms = Math.sqrt(sum / Math.max(samples.length, 1));
  drawWaveform(samples);
  els.waveformState.textContent = rms > 0.01 ? "收音中" : "低能量";
  setEnergyLevel(rms);
  els.micLight.classList.toggle("live", rms > 0.01);
  updateDockMic(rms > 0.01 ? "收音中" : "低能量", rms > 0.01 ? "live" : "idle");
  const dot = els.micLight.querySelector("span");
  dot.style.transform = `scale(${1 + Math.min(0.55, rms * 5)})`;
}

async function loadStatus() {
  const response = await fetch(apiUrl("/api/status"), { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`后端状态接口返回 ${response.status}`);
  }
  statusData = await response.json();
  currentThreshold = Number(statusData.threshold);
  els.statusLine.textContent = `${statusData.wake_word} · ${statusData.sample_rate} Hz`;
  els.thresholdState.textContent = `阈值 ${currentThreshold.toFixed(2)}`;
  const wakeBias = Number(statusData.model_calibration?.wake_logit_bias || 0);
  const biasText = wakeBias ? ` · Loona灵敏 +${wakeBias.toFixed(2)}` : "";
  const runtimeVersion = statusData.runtime_version || statusData.frontend_runtime?.runtime_version || "";
  const runtimeText = runtimeVersion ? ` · ${runtimeVersion}` : "";
  const cooldown = Number(statusData.frontend_runtime?.cooldown_override_ms || statusData.postprocess?.cooldown_ms || 0);
  const cooldownText = cooldown ? ` · CD ${cooldown}ms` : "";
  const candidateThreshold = Number(statusData.frontend_runtime?.short_candidate_threshold || 0);
  const shortAsrText = statusData.frontend_runtime?.short_candidate_asr
    ? ` · 短促二验 ${candidateThreshold.toFixed(2)}`
    : "";
  const maxGain = Number(statusData.frontend_runtime?.input_max_gain || 1);
  const agcText = maxGain > 1 ? ` · 弱音增益 x${maxGain.toFixed(0)}` : "";
  const shortBranch = statusData.frontend_runtime?.short_audio_branch;
  const shortWindow = Number(statusData.frontend_runtime?.short_audio_window_ms || 0);
  const shortGate = Number(statusData.frontend_runtime?.short_min_base_score || 0);
  const shortBoost = Number(statusData.frontend_runtime?.short_max_boost || 0);
  const shortGateText = shortGate > 0 ? ` 基础门槛 ${shortGate.toFixed(2)}` : "";
  const shortBoostText = shortBoost > 0 ? ` 补强上限 +${shortBoost.toFixed(2)}` : "";
  const shortBranchText = shortBranch ? ` · 短音分支 ${shortWindow}ms${shortGateText}${shortBoostText}` : "";
  const vadFallbackText = statusData.asr_verifier?.vad_fallback_enabled ? " · 弱音兜底" : "";
  const guardText = statusData.speech_context_guard?.enabled ? " · 严格文本二验 · 连续说话保护" : "";
  const denoiseText = statusData.denoise?.enabled ? " · 降噪开启" : "";
  const deviceText = `设备 ${statusData.device}${runtimeText}${denoiseText}${statusData.asr_verifier?.enabled ? " · ASR二验" : ""}${guardText}${vadFallbackText}${shortAsrText}${shortBranchText}${agcText}${biasText}${cooldownText}`;
  els.deviceState.dataset.baseText = deviceText;
  els.deviceState.textContent = deviceText;
  els.thresholdSlider.value = currentThreshold.toFixed(2);
  els.thresholdInput.value = currentThreshold.toFixed(2);
}

async function connect() {
  if (socket && socket.readyState === WebSocket.OPEN) {
    return;
  }
  await loadStatus();
  socket = new WebSocket(websocketUrl("/ws/detect"));
  socket.onopen = () => {
    els.statusLine.textContent = `${statusData.wake_word} · 已连接`;
    logEvent("已连接");
    sendThreshold(currentThreshold);
    updateButtons();
  };
  socket.onclose = () => {
    els.statusLine.textContent = "已断开";
    logEvent("已断开");
    updateButtons();
  };
  socket.onmessage = (event) => {
    const data = JSON.parse(event.data);
    if (data.type === "score") {
      setScore(data.score, data.trigger, data.state || {});
      const verifier = data.state && data.state.asr_verifier;
      if (verifier) {
        const verdict = verifier.accepted ? "通过" : "拒绝";
        const text = verifier.transcript_or_label || verifier.reason;
        const fallbackText = verifier.fallback_used ? " 弱音兜底" : "";
        logEvent(`ASR二验${verdict}${fallbackText} ${text} ${Math.round(verifier.latency_ms)}ms`);
      }
    }
    if (data.type === "threshold") {
      currentThreshold = Number(data.threshold);
      els.thresholdState.textContent = `阈值 ${currentThreshold.toFixed(2)}`;
      logEvent(`阈值 ${currentThreshold.toFixed(2)}`);
    }
  };
}

function sendThreshold(value) {
  currentThreshold = Math.max(0, Math.min(1, Number(value)));
  els.thresholdSlider.value = currentThreshold.toFixed(2);
  els.thresholdInput.value = currentThreshold.toFixed(2);
  els.thresholdState.textContent = `阈值 ${currentThreshold.toFixed(2)}`;
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify({ type: "set_threshold", threshold: currentThreshold }));
  }
}

function downsample(input, inputRate, outputRate) {
  if (inputRate === outputRate) return Array.from(input);
  const ratio = inputRate / outputRate;
  const length = Math.floor(input.length / ratio);
  const output = new Array(length);
  for (let index = 0; index < length; index += 1) {
    const start = Math.floor(index * ratio);
    const end = Math.min(input.length, Math.floor((index + 1) * ratio));
    let sum = 0;
    for (let cursor = start; cursor < end; cursor += 1) sum += input[cursor];
    output[index] = sum / Math.max(1, end - start);
  }
  return output;
}

function resetRunState() {
  pending = [];
  currentTestSamples = [];
  maxScore = 0;
  triggerCount = 0;
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify({ type: "reset" }));
  }
}

function rememberSamples(samples) {
  rollingSamples.push(...samples);
  const maxRolling = targetSampleRate * rollingSeconds;
  if (rollingSamples.length > maxRolling) {
    rollingSamples = rollingSamples.slice(rollingSamples.length - maxRolling);
  }
  if (activeMode === "single" || activeMode === "file") {
    currentTestSamples.push(...samples);
  }
  updateButtons();
}

function sendSamples(samples, timestampMs) {
  rememberSamples(samples);
  pending.push(...samples);
  while (pending.length >= chunkSize) {
    const chunk = pending.slice(0, chunkSize);
    pending = pending.slice(chunkSize);
    if (socket && socket.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ samples: chunk, timestamp_ms: Math.round(timestampMs) }));
    }
  }
}

async function ensureMic() {
  await connect();
  if (mediaStream) return;
  audioContext = new AudioContext();
  mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  sourceNode = audioContext.createMediaStreamSource(mediaStream);
  processorNode = audioContext.createScriptProcessor(2048, 1, 1);
  streamStartedAt = performance.now();
  processorNode.onaudioprocess = (event) => {
    const input = event.inputBuffer.getChannelData(0);
    const samples = downsample(input, audioContext.sampleRate, targetSampleRate);
    setMicLevel(samples);
    sendSamples(samples, performance.now() - streamStartedAt);
  };
  sourceNode.connect(processorNode);
  processorNode.connect(audioContext.destination);
  logEvent("麦克风已开启");
  updateButtons();
}

async function stopMic() {
  clearTimeout(singleTimer);
  if (processorNode) processorNode.disconnect();
  if (sourceNode) sourceNode.disconnect();
  if (mediaStream) mediaStream.getTracks().forEach((track) => track.stop());
  if (audioContext) await audioContext.close();
  processorNode = undefined;
  sourceNode = undefined;
  mediaStream = undefined;
  audioContext = undefined;
  els.micLight.classList.remove("live");
  els.micLight.querySelector("span").style.transform = "";
  resetEnergyLevel();
  resetWaveform();
  updateDockMic("待机", "idle");
  setMode("idle");
  logEvent("麦克风已停止");
  updateButtons();
}

async function startContinuous() {
  resetRunState();
  setMode("continuous");
  setResult("idle", "监听中");
  await ensureMic();
}

async function startSingleTest() {
  resetRunState();
  setMode("single");
  setResult("idle", "请说 loona");
  await ensureMic();
  clearTimeout(singleTimer);
  singleTimer = setTimeout(() => finishSingleTest(false), singleTestMs);
}

async function finishSingleTest(success) {
  if (activeMode !== "single") return;
  clearTimeout(singleTimer);
  setResult(success ? "success" : "fail", success ? "成功" : "失败");
  playCue(success ? "success" : "fail");
  logEvent(success ? "单次测试成功" : "单次测试失败");
  if (els.autoRecordToggle.checked) {
    await saveRecording(success ? "wake_success" : "wake_miss", "single", currentTestSamples.slice());
  }
  await stopMic();
}

async function saveRecording(result, mode = activeMode, samples = currentTestSamples.length ? currentTestSamples : rollingSamples) {
  if (!samples.length) return;
  const response = await fetch(apiUrl("/api/recordings"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      samples,
      sample_rate: targetSampleRate,
      result,
      mode,
      threshold: currentThreshold,
      max_score: maxScore,
      trigger_count: triggerCount,
    }),
  });
  const payload = await response.json();
  const path = payload.wav_path || "已保存";
  els.recordingState.textContent = path;
  logEvent(`已保存${resultLabels[result] || result}`);
}

async function testFile(file) {
  await connect();
  resetRunState();
  setMode("file");
  setResult("idle", "正在测试文件");
  const context = new AudioContext();
  const buffer = await context.decodeAudioData(await file.arrayBuffer());
  const channel = buffer.getChannelData(0);
  const samples = downsample(channel, buffer.sampleRate, targetSampleRate);
  for (let offset = 0; offset < samples.length; offset += chunkSize) {
    const chunk = samples.slice(offset, offset + chunkSize);
    sendSamples(chunk, (offset / targetSampleRate) * 1000);
    await new Promise((resolve) => setTimeout(resolve, 8));
  }
  await context.close();
  await new Promise((resolve) => setTimeout(resolve, 250));
  const success = triggerCount > 0;
  setResult(success ? "success" : "fail", success ? "成功" : "失败");
  playCue(success ? "success" : "fail");
  if (els.autoRecordToggle.checked) {
    await saveRecording(success ? "wake_success" : "wake_miss", "file", currentTestSamples.slice());
  }
  logEvent(`文件测试完成 ${file.name}`);
  setMode("idle");
}

els.connectBtn.addEventListener("click", connect);
els.singleBtn.addEventListener("click", startSingleTest);
els.continuousBtn.addEventListener("click", startContinuous);
els.stopBtn.addEventListener("click", stopMic);
els.thresholdSlider.addEventListener("input", (event) => sendThreshold(event.target.value));
els.thresholdInput.addEventListener("change", (event) => sendThreshold(event.target.value));
els.saveWakeBtn.addEventListener("click", () => saveRecording("wake_success"));
els.saveMissBtn.addEventListener("click", () => saveRecording("wake_miss"));
els.saveFalseWakeBtn.addEventListener("click", () => saveRecording("false_wake", "hard_negative"));
els.fileInput.addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (file) await testFile(file);
});

initializeEnergyBars();
resetEnergyLevel();
resetWaveform();
updateDockMic("待机", "idle");
updateDockWake("空闲", "idle");
window.addEventListener("resize", () => drawWaveform());

loadStatus()
  .then(updateButtons)
  .catch((error) => {
    els.statusLine.textContent = "后端不可用，请打开 http://127.0.0.1:7860/";
    logEvent(error.message || "后端不可用");
  });
