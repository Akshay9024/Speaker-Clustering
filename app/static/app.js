"use strict";

(() => {
  const byId = (id) => document.getElementById(id);
  const ui = Object.fromEntries([
    "inputPanel", "uploadTab", "recordTab", "uploadPanel", "recordPanel", "dropZone", "fileInput",
    "fileLimit", "preview", "fileName", "fileMeta", "removeFile", "audioPreview",
    "previewHint", "notice", "noticeText", "dismissNotice", "analyse", "analyseText",
    "analyseIcon", "analyseSpinner", "actionHint", "resultPanel", "resultBadge",
    "speakerCount", "resultHeading", "resultDescription", "processing", "processingText",
    "processingHint", "analysisTime", "metrics", "audioDuration", "speechDuration",
    "checkResult", "startAgain", "connection", "connectionText", "reconnect",
    "recordButton", "recordButtonText", "recorder", "recordingLabel", "recordTime",
    "micHelp", "cancelRecording", "levelMeter",
  ].map((id) => [id, byId(id)]));
  const state = {
    file: null, source: "upload", mode: "upload", previewUrl: null, duration: null,
    ready: false, serviceStatus: "connecting", busy: false, jobId: null, pendingMic: false, recording: false,
    stopping: false, recorder: null, stream: null, discardRecording: false,
    micWaitCancel: null, micPreview: "idle",
    audioContext: null, meterFrame: null, recordTimer: null, elapsedTimer: null,
    captureVersion: 0, maxBytes: 450 * 1024 * 1024, maxDuration: 3600,
  };
  const MAX_WAIT_MS = 30 * 60 * 1000;
  const UPLOAD_IDLE_MS = 2 * 60 * 1000;
  const STATUS_MAX_RETRIES = 3;
  const STATUS_RETRY_DELAY_MS = 1000;
  const MIC_READY_WAIT_MS = 3000;
  const MIC_INTERRUPTED = "Recording was interrupted because the microphone became unavailable. "
    + "End any calls, close other apps using the microphone, then record again or upload a voice note.";
  const MIC_UNREADABLE = "This microphone recording could not be read. "
    + "End any calls, close other apps using the microphone, then record again or upload a voice note.";
  let activeRequest = null;

  function clock(seconds) {
    const safe = Math.max(0, Math.floor(Number(seconds) || 0));
    const hours = Math.floor(safe / 3600);
    const minutes = Math.floor(safe / 60) % 60;
    const rest = safe % 60;
    return (hours ? String(hours).padStart(2, "0") + ":" : "")
      + String(minutes).padStart(2, "0") + ":" + String(rest).padStart(2, "0");
  }

  function sizeLabel(bytes) {
    return bytes < 1024 * 1024
      ? Math.max(1, Math.round(bytes / 1024)) + " KB"
      : (bytes / (1024 * 1024)).toFixed(bytes < 10 * 1024 * 1024 ? 1 : 0) + " MB";
  }

  function showNotice(message) {
    ui.noticeText.textContent = message;
    ui.notice.hidden = false;
  }

  function clearNotice() {
    ui.notice.hidden = true;
    ui.noticeText.textContent = "";
  }

  function updateControls() {
    const capturing = state.pendingMic || state.recording || state.stopping;
    const locked = state.busy || capturing;
    const tooLong = state.maxDuration > 0 && Number.isFinite(state.duration)
      && state.duration > state.maxDuration;
    const tooLarge = state.file && state.file.size > state.maxBytes;
    const uncheckedMic = state.source === "microphone" && state.micPreview !== "ready";
    ui.uploadTab.disabled = locked;
    ui.recordTab.disabled = locked;
    ui.dropZone.disabled = locked;
    ui.fileInput.disabled = locked;
    ui.removeFile.disabled = locked;
    ui.analyse.disabled = locked || !state.file || !state.ready || tooLong || tooLarge || uncheckedMic;
    ui.analyseText.textContent = state.busy ? "Analysing audio…"
      : state.jobId ? "Check analysis status"
        : state.file && state.source === "microphone" && state.micPreview === "checking"
          ? "Checking recording…" : "Estimate speakers";
    ui.recordButton.disabled = state.busy || state.pendingMic || state.stopping;
    ui.cancelRecording.hidden = !state.pendingMic && !state.recording;
    if (state.recording) {
      ui.recordButtonText.textContent = "Stop recording";
    } else if (state.pendingMic) {
      ui.recordButtonText.textContent = state.stream ? "Waiting for microphone…" : "Waiting for permission…";
    } else if (state.stopping) {
      ui.recordButtonText.textContent = "Saving recording…";
    } else {
      ui.recordButtonText.textContent = state.source === "microphone" && state.file
        ? "Record again" : "Start recording";
    }
    if (state.busy) {
      ui.actionHint.textContent = "Your audio is being analysed. Longer recordings take more time.";
    } else if (state.pendingMic) {
      ui.actionHint.textContent = state.stream
        ? "Waiting for your microphone. End any calls or close other apps using it."
        : "Allow microphone access in your browser, or cancel to use a file.";
    } else if (state.recording || state.stopping) {
      ui.actionHint.textContent = "Stop recording to preview and analyse your audio.";
    } else if (!state.ready) {
      ui.actionHint.textContent = state.serviceStatus === "loading"
        ? "The analysis service is starting. You can prepare your audio while you wait."
        : state.serviceStatus === "error"
          ? "Analysis is unavailable. You can still record and preview your audio."
          : "Connect to the analysis service to continue.";
    } else if (tooLong || tooLarge) {
      ui.actionHint.textContent = "Choose a shorter or smaller recording within the server limits.";
    } else if (state.file && uncheckedMic) {
      ui.actionHint.textContent = state.micPreview === "checking"
        ? "Checking your recording. Tap Play if it does not load, or record a fresh take."
        : "Record a fresh take or upload a voice note to continue.";
    } else if (state.file) {
      ui.actionHint.textContent = "Listen to your clip, then estimate the speaker count.";
    } else {
      ui.actionHint.textContent = "Choose a file or record some audio to begin.";
    }
  }

  function resetResult() {
    ui.resultPanel.dataset.state = "idle";
    ui.resultBadge.dataset.state = "idle";
    ui.resultBadge.textContent = state.file ? "Ready to analyse" : "Ready when you are";
    ui.speakerCount.textContent = "—";
    ui.resultHeading.textContent = "Every conversation starts somewhere.";
    ui.resultDescription.textContent = "Add your audio, then estimate the number of distinct speakers.";
    ui.processing.hidden = true;
    ui.metrics.hidden = true;
    ui.checkResult.hidden = true;
    ui.startAgain.hidden = true;
  }

  function updateFileMeta() {
    if (!state.file) return;
    const details = [state.source === "microphone" ? "Microphone recording" : "Selected file",
      sizeLabel(state.file.size)];
    if (Number.isFinite(state.duration)) details.push(clock(state.duration));
    ui.fileMeta.textContent = details.join(" · ");
  }

  function clearSelection() {
    ui.audioPreview.pause();
    ui.audioPreview.removeAttribute("src");
    ui.audioPreview.load();
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
    state.file = null;
    state.previewUrl = null;
    state.duration = null;
    state.jobId = null;
    state.micPreview = "idle";
    ui.fileInput.value = "";
    ui.preview.hidden = true;
    ui.previewHint.hidden = true;
    resetResult();
    updateControls();
  }

  function selectFile(file, source = "upload", recordedDuration = null) {
    if (!file || state.busy) return;
    if (!file.size) {
      showNotice("This file is empty. Choose a recording that contains audio.");
      return;
    }
    if (file.size > state.maxBytes) {
      showNotice("This recording is larger than the " + sizeLabel(state.maxBytes)
        + " limit. Choose a smaller file.");
      return;
    }
    clearSelection();
    clearNotice();
    state.file = file;
    state.source = source;
    state.micPreview = source === "microphone" ? "checking" : "idle";
    state.duration = recordedDuration;
    state.previewUrl = URL.createObjectURL(file);
    ui.fileName.textContent = file.name;
    ui.fileName.title = file.name;
    ui.audioPreview.preload = source === "microphone" ? "auto" : "metadata";
    ui.audioPreview.src = state.previewUrl;
    ui.audioPreview.load();
    ui.preview.hidden = false;
    if (source === "microphone") {
      ui.previewHint.textContent = "Checking your recording. Tap Play if it does not load, or record a fresh take.";
      ui.previewHint.hidden = false;
    }
    updateFileMeta();
    resetResult();
    updateControls();
  }

  function setMode(mode) {
    if (state.busy || state.pendingMic || state.recording || state.stopping) return;
    state.mode = mode;
    const upload = mode === "upload";
    ui.uploadTab.setAttribute("aria-selected", String(upload));
    ui.recordTab.setAttribute("aria-selected", String(!upload));
    ui.uploadTab.tabIndex = upload ? 0 : -1;
    ui.recordTab.tabIndex = upload ? -1 : 0;
    ui.uploadPanel.hidden = !upload;
    ui.recordPanel.hidden = upload;
    if (!upload) {
      if (!window.isSecureContext) {
        ui.micHelp.textContent = "Open this site over HTTPS or localhost to use your microphone.";
      } else if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
        ui.micHelp.textContent = "Recording is unavailable in this browser. You can upload a voice note instead.";
      }
      requestAnimationFrame(() => drawMeter());
    }
    updateControls();
  }

  function responseError(status, body) {
    const error = new Error(typeof body?.detail === "string" ? body.detail
      : "The request failed (" + status + "). Please try again.");
    error.status = status;
    error.data = body;
    error.retryable = [408, 429, 500, 502, 503, 504].includes(status);
    return error;
  }

  async function requestJSON(url, options = {}, timeoutMs = 20000, analysisRequest = false) {
    const controller = new AbortController();
    if (analysisRequest) activeRequest = controller;
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const response = await fetch(url, { ...options, signal: controller.signal, cache: "no-store" });
      let body = null;
      try {
        body = await response.json();
      } catch (error) {
        if (error.name === "AbortError" || error instanceof TypeError) throw error;
        if (response.ok) {
          throw new Error("The server returned an unreadable response. Please try again.");
        }
      }
      if (!response.ok) throw responseError(response.status, body);
      return body;
    } catch (error) {
      if (error.name === "AbortError" || error instanceof TypeError) {
        const failure = new Error(error.name === "AbortError"
          ? "The server took too long to respond. Check your connection and try again."
          : "Cannot reach the analysis service. Check your connection and try again.");
        failure.retryable = true;
        throw failure;
      }
      throw error;
    } finally {
      clearTimeout(timer);
      if (activeRequest === controller) activeRequest = null;
    }
  }

  function uploadAudio(file) {
    return new Promise((resolve, reject) => {
      const request = new XMLHttpRequest();
      let timer = null;
      let settled = false;
      let uploaded = false;
      let lastLoaded = 0;

      function finish(error, body = null) {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        if (activeRequest === request) activeRequest = null;
        if (error) reject(error); else resolve(body);
      }

      function watchProgress() {
        // Allow long transfers while bounding periods with no upload progress.
        clearTimeout(timer);
        timer = setTimeout(() => {
          finish(new Error(uploaded
            ? "Your audio was sent, but the server did not confirm receipt. Check the server before uploading again."
            : "The upload made no progress for two minutes. Check your connection and try again."));
          request.abort();
        }, UPLOAD_IDLE_MS);
      }

      request.upload.addEventListener("progress", (event) => {
        if (settled || event.loaded <= lastLoaded) return;
        lastLoaded = event.loaded;
        watchProgress();
        ui.processingText.textContent = "Uploading your audio"
          + (event.lengthComputable ? " · " + Math.min(100, Math.floor(event.loaded / event.total * 100)) + "%" : "");
        ui.processingHint.textContent = "Transferred " + sizeLabel(event.loaded)
          + (event.lengthComputable ? " of " + sizeLabel(event.total) : "")
          + ". Larger recordings may take several minutes to upload.";
      });
      request.upload.addEventListener("load", () => {
        if (settled) return;
        uploaded = true;
        watchProgress();
        ui.processingText.textContent = "Waiting for upload confirmation";
        ui.processingHint.textContent = "Your audio has been sent. Waiting for the server to accept it.";
      });
      request.addEventListener("load", () => {
        if (request.status < 200 || request.status >= 300) {
          finish(responseError(request.status, request.response));
        } else if (!request.response || typeof request.response !== "object") {
          finish(new Error("The server returned an unreadable upload response. Check the server before uploading again."));
        } else {
          finish(null, request.response);
        }
      });
      request.addEventListener("error", () => finish(new Error(
        "The upload connection was interrupted. Check your connection and server before trying again."
      )));
      request.addEventListener("abort", () => finish(new Error("The upload was interrupted.")));
      request.open("POST", "/diarize");
      request.responseType = "json";
      activeRequest = request;
      const form = new FormData();
      form.append("file", file, file.name);
      ui.processingText.textContent = "Uploading your audio · 0%";
      ui.processingHint.textContent = "Keep this page open. Larger recordings may take several minutes to upload.";
      ui.actionHint.textContent = "Your audio is uploading. Keep this page open until it finishes.";
      watchProgress();
      try {
        request.send(form);
      } catch (error) {
        finish(error);
      }
    });
  }

  async function checkConnection() {
    ui.reconnect.disabled = true;
    try {
      const health = await requestJSON("/healthz", {}, 10000);
      if (!health.ok) throw new Error("Service is not ready");
      state.ready = true;
      state.serviceStatus = "ready";
      if (Number.isFinite(health.max_upload_bytes) && health.max_upload_bytes > 0) {
        state.maxBytes = health.max_upload_bytes;
      }
      if (Number.isFinite(health.max_duration_sec) && health.max_duration_sec >= 0) {
        state.maxDuration = health.max_duration_sec;
      }
      ui.connection.dataset.state = "ready";
      ui.connectionText.textContent = "Service ready";
      ui.reconnect.hidden = true;
      ui.fileLimit.textContent = "Up to " + sizeLabel(state.maxBytes)
        + (state.maxDuration ? " / " + Math.round(state.maxDuration / 60) + " min" : "");
      if (!health.ffmpeg_available) {
        ui.fileLimit.textContent += " · WAV / FLAC recommended";
      }
    } catch (error) {
      state.ready = false;
      state.serviceStatus = error.data?.status || "offline";
      ui.connection.dataset.state = state.serviceStatus === "loading" ? "loading" : "offline";
      ui.connectionText.textContent = state.serviceStatus === "loading" ? "Service starting"
        : state.serviceStatus === "error" ? "Analysis unavailable" : "Service offline";
      ui.reconnect.textContent = state.serviceStatus === "offline" ? "Retry connection" : "Check service";
      ui.reconnect.hidden = false;
      ui.fileLimit.textContent = "Server connection needed";
    } finally {
      ui.reconnect.disabled = false;
      updateControls();
    }
  }

  function setBusy(busy) {
    state.busy = busy;
    ui.analyseIcon.toggleAttribute("hidden", busy);
    ui.analyseSpinner.hidden = !busy;
    ui.inputPanel?.setAttribute("aria-busy", String(busy));
    if (!busy) clearInterval(state.elapsedTimer);
    updateControls();
  }

  function startProcessing() {
    clearNotice();
    resetResult();
    setBusy(true);
    ui.resultPanel.dataset.state = "busy";
    ui.resultBadge.textContent = "Analysis in progress";
    ui.resultHeading.textContent = "Listening for distinct voices.";
    ui.resultDescription.textContent = "Your estimate will appear here when the analysis is complete.";
    ui.processing.hidden = false;
    ui.analysisTime.textContent = "00:00";
    const started = performance.now();
    state.elapsedTimer = setInterval(() => {
      ui.analysisTime.textContent = clock((performance.now() - started) / 1000);
    }, 1000);
    if (window.matchMedia("(max-width: 680px)").matches) {
      ui.resultPanel.scrollIntoView({
        behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth",
        block: "nearest",
      });
    }
  }

  async function pollJob(jobId) {
    const started = performance.now();
    let failures = 0;
    while (performance.now() - started < MAX_WAIT_MS) {
      let job;
      try {
        job = await requestJSON("/jobs/" + encodeURIComponent(jobId), {}, 20000, true);
        failures = 0;
      } catch (error) {
        if (!error.retryable || failures >= STATUS_MAX_RETRIES) throw error;
        failures += 1;
        ui.processingText.textContent = "Reconnecting to your analysis";
        ui.processingHint.textContent = "Retrying status check (" + failures + " of " + STATUS_MAX_RETRIES
          + "). Your audio will not be uploaded again.";
        await new Promise((resolve) => setTimeout(resolve, STATUS_RETRY_DELAY_MS * 2 ** (failures - 1)));
        continue;
      }
      if (job.status === "done") {
        const result = job.result;
        if (!result || !Number.isInteger(result.num_speakers) || result.num_speakers < 0
          || !Number.isFinite(result.duration_sec) || !Number.isFinite(result.speech_sec)) {
          state.jobId = null;
          throw new Error("The server returned an incomplete estimate. Please try again.");
        }
        return result;
      }
      if (job.status === "error") {
        state.jobId = null;
        throw new Error(typeof job.error === "string" ? job.error : "Audio analysis failed.");
      }
      if (job.status !== "queued" && job.status !== "running") {
        throw new Error("The server returned an unknown analysis status. Try checking the result again.");
      }
      ui.processingText.textContent = job.status === "queued" ? "Waiting in the analysis queue" : "Analysing your recording";
      ui.processingHint.textContent = job.status === "queued"
        ? "Another recording is being processed. Yours will start when it is ready."
        : "Detecting speech and comparing voices. Longer clips can take more time.";
      await new Promise((resolve) => setTimeout(resolve, 1500));
    }
    throw new Error("This analysis is taking longer than expected. Use “Check analysis status” to reconnect.");
  }

  function showResult(result) {
    const count = result.num_speakers;
    state.jobId = null;
    ui.resultPanel.dataset.state = "done";
    ui.resultBadge.dataset.state = "done";
    ui.resultBadge.textContent = "Analysis complete";
    ui.speakerCount.textContent = String(count);
    ui.resultHeading.textContent = count ? (count === 1 ? "One distinct speaker." : count + " distinct speakers.")
      : "No analysable speech found.";
    ui.resultDescription.textContent = count
      ? "The estimated number of distinct voices in your recording."
      : result.speech_sec > 0
        ? "Some speech was found, but it was too brief to analyse. Try a longer, clearer clip."
        : "Try a recording with clear, audible conversation.";
    ui.audioDuration.textContent = clock(result.duration_sec);
    ui.speechDuration.textContent = clock(result.speech_sec);
    ui.processing.hidden = true;
    ui.metrics.hidden = false;
    ui.startAgain.hidden = false;
    ui.checkResult.hidden = true;
  }

  async function analyse(resume = false) {
    if (state.busy || state.pendingMic || state.recording || state.stopping) return;
    if (state.jobId) resume = true;
    if (!resume && (!state.file || !state.ready
      || (state.source === "microphone" && state.micPreview !== "ready"))) return;
    if (resume && !state.jobId) return;
    ui.audioPreview.pause();
    startProcessing();
    try {
      if (!resume) {
        const response = await uploadAudio(state.file);
        if (typeof response.job_id !== "string" || !response.job_id) {
          throw new Error("The server did not return an analysis ID. Please try again.");
        }
        state.jobId = response.job_id;
      }
      ui.actionHint.textContent = "Your audio is being analysed. Longer recordings take more time.";
      showResult(await pollJob(state.jobId));
    } catch (error) {
      if (error.status === 404) state.jobId = null;
      ui.resultPanel.dataset.state = "error";
      ui.resultBadge.textContent = state.jobId ? "Connection interrupted" : "Needs another try";
      ui.resultHeading.textContent = state.jobId ? "Your result may still be on its way." : "Let’s try that again.";
      ui.resultDescription.textContent = state.jobId
        ? "Your job is saved on the server. Check its status to continue waiting."
        : "Review the message beside your audio, then try again.";
      ui.processing.hidden = true;
      ui.checkResult.hidden = !state.jobId;
      showNotice(error.message || "Something went wrong. Please try again.");
    } finally {
      setBusy(false);
    }
  }

  function drawMeter(analyser = null, samples = null) {
    const canvas = ui.levelMeter;
    const context = canvas.getContext("2d");
    if (!context) return;
    const width = Math.max(1, canvas.getBoundingClientRect().width);
    const height = 55;
    const ratio = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
    }
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    if (analyser) analyser.getByteTimeDomainData(samples);
    context.lineWidth = 2;
    context.strokeStyle = state.recording ? "#b4aaff" : "#465370";
    context.beginPath();
    const length = samples ? samples.length : 2;
    for (let index = 0; index < length; index += 1) {
      const x = (index / (length - 1)) * width;
      const y = samples ? height / 2 + ((samples[index] - 128) / 128) * height * .45 : height / 2;
      if (index === 0) context.moveTo(x, y); else context.lineTo(x, y);
    }
    context.stroke();
    if (state.recording && analyser) {
      state.meterFrame = requestAnimationFrame(() => drawMeter(analyser, samples));
    }
  }

  function waitForMicrophone(stream) {
    const tracks = stream.getAudioTracks();
    return new Promise((resolve, reject) => {
      let settled = false;
      let timer = null;
      const finish = (error = null) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        tracks.forEach((track) => {
          track.removeEventListener("unmute", check);
          track.removeEventListener("ended", check);
        });
        if (state.micWaitCancel === cancel) state.micWaitCancel = null;
        if (error) reject(error); else resolve();
      };
      const check = () => {
        if (!tracks.length || tracks.some((track) => track.readyState !== "live" || !track.enabled)) {
          finish(new DOMException("Microphone unavailable", "NotReadableError"));
        } else if (tracks.every((track) => !track.muted)) {
          finish();
        }
      };
      const cancel = () => finish(new DOMException("Recording cancelled", "AbortError"));
      state.micWaitCancel = cancel;
      tracks.forEach((track) => {
        track.addEventListener("unmute", check);
        track.addEventListener("ended", check);
      });
      timer = setTimeout(() => finish(new DOMException("Microphone unavailable", "NotReadableError")), MIC_READY_WAIT_MS);
      check();
    });
  }

  function releaseMicrophone() {
    clearInterval(state.recordTimer);
    cancelAnimationFrame(state.meterFrame);
    if (state.micWaitCancel) state.micWaitCancel();
    if (state.stream) state.stream.getTracks().forEach((track) => {
      track.onmute = null;
      track.onended = null;
      track.stop();
    });
    state.stream = null;
    if (state.audioContext) state.audioContext.close().catch(() => {});
    state.audioContext = null;
    state.recorder = null;
    state.recording = false;
    state.pendingMic = false;
    state.stopping = false;
    ui.recorder.dataset.state = "idle";
    ui.recordingLabel.textContent = "YOUR MICROPHONE";
    updateControls();
    drawMeter();
  }

  function stopRecording(discard = false) {
    if (state.pendingMic) {
      state.captureVersion += 1;
      releaseMicrophone();
      return;
    }
    state.discardRecording = state.discardRecording || discard;
    if (state.recorder && state.recorder.state !== "inactive") {
      state.stopping = true;
      state.recording = false;
      state.recorder.stop();
      clearInterval(state.recordTimer);
      updateControls();
    }
  }

  async function startRecording() {
    if (state.busy || state.stopping || state.pendingMic) return;
    if (state.recording) return stopRecording();
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      showNotice(!window.isSecureContext
        ? "Microphone recording needs HTTPS or localhost. Open a secure connection or upload an audio file."
        : "This browser does not support audio recording. Upload a voice note instead.");
      return;
    }
    clearNotice();
    const version = ++state.captureVersion;
    state.pendingMic = true;
    updateControls();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
        video: false,
      });
      if (version !== state.captureVersion) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      state.stream = stream;
      updateControls();
      await waitForMicrophone(stream);
      if (version !== state.captureVersion) return;
      const tracks = stream.getAudioTracks();
      const mime = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/mp4"]
        .find((type) => MediaRecorder.isTypeSupported(type));
      const recorder = mime ? new MediaRecorder(stream, { mimeType: mime }) : new MediaRecorder(stream);
      const chunks = [];
      let bytes = 0;
      let recordingError = false;
      const started = performance.now();
      state.recorder = recorder;
      state.pendingMic = false;
      state.recording = true;
      state.discardRecording = false;
      clearSelection();
      ui.recordTime.textContent = "00:00";
      ui.recorder.dataset.state = "recording";
      ui.recordingLabel.textContent = "RECORDING IN PROGRESS";
      ui.micHelp.textContent = "Recording from your microphone. Stop when your conversation is ready.";
      recorder.ondataavailable = (event) => {
        if (version !== state.captureVersion || state.recorder !== recorder) return;
        if (event.data.size) {
          chunks.push(event.data);
          bytes += event.data.size;
          if (bytes > state.maxBytes && recorder.state !== "inactive") {
            showNotice("The recording reached the file-size limit. Try a shorter clip.");
            stopRecording();
          }
        }
      };
      recorder.onerror = () => {
        if (version !== state.captureVersion || state.recorder !== recorder) return;
        recordingError = true;
        showNotice("The microphone stopped unexpectedly. Check the device and try recording again.");
        stopRecording(true);
        if (recorder.state === "inactive") releaseMicrophone();
      };
      recorder.onstop = () => {
        if (version !== state.captureVersion || state.recorder !== recorder) return;
        const duration = (performance.now() - started) / 1000;
        const interrupted = tracks.some((track) => track.muted || !track.enabled || track.readyState !== "live");
        const discard = state.discardRecording || recordingError || interrupted;
        if (interrupted && !state.discardRecording) showNotice(MIC_INTERRUPTED);
        const type = recorder.mimeType || chunks[0]?.type || "audio/webm";
        releaseMicrophone();
        ui.micHelp.textContent = discard
          ? "Record a fresh take when your microphone is available, or upload a voice note."
          : "Preview your recording below, or record a fresh take.";
        if (!discard) {
          const blob = new Blob(chunks, { type });
          if (!blob.size) {
            showNotice("No audio was saved. End any calls, then record again or upload a voice note.");
            return;
          }
          const extension = type.includes("mp4") ? "m4a" : type.includes("ogg") ? "ogg" : "webm";
          const name = "recording-" + new Date().toISOString().replace(/[:.]/g, "-") + "." + extension;
          selectFile(new File([blob], name, { type }), "microphone", duration);
        }
      };
      const interrupted = () => {
        if (version !== state.captureVersion || state.recorder !== recorder
          || (!state.recording && !state.stopping)) return;
        recordingError = true;
        showNotice(MIC_INTERRUPTED);
        stopRecording(true);
      };
      tracks.forEach((track) => {
        track.onmute = interrupted;
        track.onended = interrupted;
      });
      recorder.start(1000);
      state.recordTimer = setInterval(() => {
        if (tracks.some((track) => track.muted || !track.enabled || track.readyState !== "live")) {
          interrupted();
          return;
        }
        const duration = (performance.now() - started) / 1000;
        ui.recordTime.textContent = clock(duration);
        if (state.maxDuration && duration >= state.maxDuration - .25) {
          stopRecording();
        }
      }, 200);
      try {
        const AudioContextClass = window.AudioContext || window.webkitAudioContext;
        if (AudioContextClass) {
          state.audioContext = new AudioContextClass();
          const analyser = state.audioContext.createAnalyser();
          analyser.fftSize = 256;
          state.audioContext.createMediaStreamSource(stream).connect(analyser);
          drawMeter(analyser, new Uint8Array(analyser.fftSize));
        }
      } catch {
        // The level meter is optional; MediaRecorder still captures the audio.
        drawMeter();
      }
      updateControls();
    } catch (error) {
      if (version !== state.captureVersion) return;
      releaseMicrophone();
      const messages = {
        NotAllowedError: "Microphone access was denied. Allow it in your browser’s site settings, or upload an audio file.",
        NotFoundError: "No microphone was found. Connect one, or upload an audio file.",
        NotReadableError: "The microphone is unavailable. End any calls, close other apps using it, then try again or upload a voice note.",
        SecurityError: "This browser blocked microphone access. Use HTTPS or localhost, or upload a file.",
      };
      showNotice(messages[error.name] || "Recording could not start. Check your microphone and try again.");
    }
  }

  ui.uploadTab.addEventListener("click", () => setMode("upload"));
  ui.recordTab.addEventListener("click", () => setMode("record"));
  [ui.uploadTab, ui.recordTab].forEach((tab) => tab.addEventListener("keydown", (event) => {
    if (["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) {
      event.preventDefault();
      const mode = event.key === "Home" ? "upload" : event.key === "End" ? "record"
        : state.mode === "upload" ? "record" : "upload";
      setMode(mode);
      (mode === "upload" ? ui.uploadTab : ui.recordTab).focus();
    }
  }));
  ui.dropZone.addEventListener("click", () => ui.fileInput.click());
  ui.fileInput.addEventListener("change", () => selectFile(ui.fileInput.files[0]));
  ["dragenter", "dragover"].forEach((name) => ui.dropZone.addEventListener(name, (event) => {
    event.preventDefault();
    if (!state.busy) ui.dropZone.classList.add("over");
  }));
  ["dragleave", "drop"].forEach((name) => ui.dropZone.addEventListener(name, (event) => {
    event.preventDefault();
    ui.dropZone.classList.remove("over");
  }));
  ui.dropZone.addEventListener("drop", (event) => {
    if (state.busy) return;
    if (event.dataTransfer.files.length > 1) {
      showNotice("Choose one recording at a time.");
      return;
    }
    selectFile(event.dataTransfer.files[0]);
  });
  window.addEventListener("dragover", (event) => event.preventDefault());
  window.addEventListener("drop", (event) => event.preventDefault());
  function rejectMicrophonePreview() {
    state.micPreview = "error";
    ui.previewHint.textContent = "This recording is unusable. Record a fresh take or upload a voice note.";
    ui.previewHint.hidden = false;
    showNotice(MIC_UNREADABLE);
    updateControls();
  }

  function confirmMicrophonePreview() {
    if (!state.file || state.source !== "microphone" || state.micPreview !== "checking"
      || ui.audioPreview.currentSrc !== state.previewUrl
      || ui.audioPreview.readyState < 2 || ui.audioPreview.error) return;
    state.micPreview = "ready";
    ui.previewHint.hidden = true;
    updateControls();
  }

  ["loadeddata", "canplay", "playing"].forEach((name) => {
    ui.audioPreview.addEventListener(name, confirmMicrophonePreview);
  });
  ui.audioPreview.addEventListener("loadedmetadata", () => {
    if (!state.file) return;
    // Recorder containers may omit duration; readable audio data validates the take.
    if (Number.isFinite(ui.audioPreview.duration)
      && (state.source !== "microphone" || ui.audioPreview.duration > 0)) {
      state.duration = ui.audioPreview.duration;
    }
    updateFileMeta();
    updateControls();
    if (state.maxDuration && state.duration > state.maxDuration) {
      showNotice("This recording exceeds the " + Math.round(state.maxDuration / 60)
        + "-minute limit. Choose a shorter clip.");
    }
  });
  ui.audioPreview.addEventListener("error", () => {
    if (!state.file || !ui.audioPreview.error) return;
    if (state.source === "microphone") {
      rejectMicrophonePreview();
      return;
    }
    ui.previewHint.textContent = "Your browser cannot preview this format. The server can still try to analyse it.";
    ui.previewHint.hidden = false;
  });
  ui.removeFile.addEventListener("click", () => { clearSelection(); clearNotice(); });
  ui.analyse.addEventListener("click", () => analyse());
  ui.checkResult.addEventListener("click", () => analyse(true));
  ui.startAgain.addEventListener("click", () => {
    clearSelection(); clearNotice(); setMode("upload"); ui.dropZone.focus();
  });
  ui.dismissNotice.addEventListener("click", clearNotice);
  ui.reconnect.addEventListener("click", checkConnection);
  ui.recordButton.addEventListener("click", startRecording);
  ui.cancelRecording.addEventListener("click", () => stopRecording(true));
  const connectionTimer = setInterval(() => { if (!state.busy) checkConnection(); }, 30000);
  window.addEventListener("pagehide", () => {
    state.captureVersion += 1;
    state.discardRecording = true;
    if (state.recorder && state.recorder.state !== "inactive") state.recorder.stop();
    releaseMicrophone();
    if (activeRequest) activeRequest.abort();
    clearInterval(connectionTimer);
    clearInterval(state.elapsedTimer);
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  });
  resetResult();
  updateControls();
  checkConnection();
})();
