// The call page: one WebRTC call to the local agent, and a listener-side latency meter.
//
// Everything stays on this machine. The peer connection has no ICE server, so the browser and
// the agent connect over host candidates only, and no STUN request leaves the computer.

const callButton = document.querySelector("#call");
const statusLine = document.querySelector("#status");
const timerLine = document.querySelector("#timer");
const latencyLine = document.querySelector("#latency");
const recordingNotice = document.querySelector("#recording");
const budgetsBox = document.querySelector("#budgets");
const agentVoice = document.querySelector("#agent-voice");

// Listener-side voice-to-voice latency: from the last moment the microphone heard the caller to
// the first moment the agent's reply reached the speaker. It adds what the server cannot see:
// the network, the browser's jitter buffer and the audio output.
const METER_INTERVAL_MS = 10;
const MIC_THRESHOLD = 0.015; // RMS level of the microphone counted as speech
const AGENT_THRESHOLD = 0.01; // RMS level of the agent's audio counted as speech
const MIN_SPEECH_MS = 250; // shorter sounds (a click, a cough) are not a turn
const PAUSE_MS = 600; // a longer silence ends a stretch of speech
const MAX_LATENCY_MS = 10_000; // a longer wait is not a reply to the last words
const PING_INTERVAL_MS = 1_000; // the agent drops a data channel that stays silent for 3 s

let call = null;
let maxCallSeconds = 300;
const latencies = [];

function setStatus(text) {
  statusLine.textContent = text;
}

function addNotice(text, state) {
  const notice = document.createElement("p");
  notice.className = state === "exhausted" ? "alert exhausted" : "alert";
  notice.textContent = text;
  budgetsBox.append(notice);
}

async function refreshStatus({ keepStatus = false } = {}) {
  try {
    const response = await fetch("/api/status", { cache: "no-store" });
    const status = await response.json();
    maxCallSeconds = status.max_call_seconds;
    recordingNotice.hidden = !status.recording;
    budgetsBox.replaceChildren();
    for (const budget of status.budgets) {
      if (budget.notice) addNotice(budget.notice, budget.state);
    }
    if (call) return;
    callButton.disabled = !status.calls_allowed || status.call_in_progress;
    if (keepStatus) return;
    if (!status.calls_allowed) setStatus("Les appels sont refusés : un budget est épuisé.");
    else if (status.call_in_progress) setStatus("Un appel est déjà en cours.");
    else setStatus("Prêt. Cliquez sur « Appeler » et autorisez le micro.");
  } catch {
    setStatus("L'agent ne répond pas. Est-il lancé (make dev) ?");
  }
}

function iceGatheringComplete(pc) {
  return new Promise((resolve) => {
    if (pc.iceGatheringState === "complete") return resolve();
    const check = () => {
      if (pc.iceGatheringState !== "complete") return;
      pc.removeEventListener("icegatheringstatechange", check);
      resolve();
    };
    pc.addEventListener("icegatheringstatechange", check);
    // Host candidates arrive at once; never wait more than two seconds for the rest.
    setTimeout(resolve, 2_000);
  });
}

async function startCall() {
  callButton.disabled = true;
  setStatus("Connexion…");
  try {
    const mic = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    const pc = new RTCPeerConnection();
    call = { pc, mic, channel: null, timers: [], audioContext: null, connectedAt: null };
    // The agent expects the microphone on the first transceiver.
    pc.addTransceiver(mic.getAudioTracks()[0], { direction: "sendrecv" });
    const channel = pc.createDataChannel("events", { ordered: true });
    call.channel = channel;
    channel.addEventListener("open", () => {
      const ping = setInterval(() => {
        if (channel.readyState === "open") channel.send("ping");
      }, PING_INTERVAL_MS);
      call?.timers.push(ping);
    });
    channel.addEventListener("message", (event) => onAgentMessage(event.data));
    pc.addEventListener("track", (event) => {
      agentVoice.srcObject = event.streams[0] ?? new MediaStream([event.track]);
      startMeter(mic, agentVoice.srcObject);
    });
    pc.addEventListener("connectionstatechange", () => {
      if (pc.connectionState === "connected") onConnected();
      if (["failed", "disconnected", "closed"].includes(pc.connectionState)) {
        endCall("Appel terminé.");
      }
    });

    await pc.setLocalDescription(await pc.createOffer());
    await iceGatheringComplete(pc);
    const response = await fetch("/api/offer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sdp: pc.localDescription.sdp, type: pc.localDescription.type }),
    });
    const body = await response.json();
    if (!response.ok) throw new Error(body.message ?? `erreur ${response.status}`);
    await pc.setRemoteDescription({ type: body.type, sdp: body.sdp });
  } catch (error) {
    const reason =
      error.name === "NotAllowedError"
        ? "Micro refusé : autorisez-le pour appeler."
        : `Échec de l'appel : ${error.message}`;
    endCall(reason);
  }
}

function onConnected() {
  if (!call || call.connectedAt !== null) return;
  call.connectedAt = performance.now();
  setStatus("En ligne. Écoutez le message d'accueil, puis parlez.");
  callButton.textContent = "Raccrocher";
  callButton.classList.add("hang-up");
  callButton.disabled = false;
  call.timers.push(setInterval(updateTimer, 250));
}

function updateTimer() {
  if (!call) return;
  const elapsed = (performance.now() - call.connectedAt) / 1000;
  const left = Math.max(0, maxCallSeconds - elapsed);
  const minutes = Math.floor(left / 60);
  const seconds = String(Math.floor(left % 60)).padStart(2, "0");
  timerLine.textContent = `Temps restant : ${minutes}:${seconds}`;
}

function endCall(message) {
  if (call) {
    const { pc, mic, timers, audioContext } = call;
    call = null;
    timers.forEach(clearInterval);
    audioContext?.close();
    mic.getTracks().forEach((track) => track.stop());
    pc.close();
  }
  agentVoice.srcObject = null;
  timerLine.textContent = "";
  callButton.textContent = "Appeler";
  callButton.classList.remove("hang-up");
  setStatus(message);
  refreshStatus({ keepStatus: true });
}

function onAgentMessage(data) {
  let message;
  try {
    message = JSON.parse(data);
  } catch {
    return;
  }
  if (message.type === "budget" && message.message) addNotice(message.message, message.state);
  else if (message.type === "call-ending") setStatus(message.message);
  else if (message.type === "call-ended") endCall(message.message);
}

function levelMeter(audioContext, stream) {
  const analyser = audioContext.createAnalyser();
  analyser.fftSize = 512;
  audioContext.createMediaStreamSource(stream).connect(analyser);
  const samples = new Float32Array(analyser.fftSize);
  return () => {
    analyser.getFloatTimeDomainData(samples);
    let sum = 0;
    for (const sample of samples) sum += sample * sample;
    return Math.sqrt(sum / samples.length);
  };
}

function startMeter(mic, agentStream) {
  if (!call || call.audioContext) return;
  const audioContext = new AudioContext();
  call.audioContext = audioContext;
  const micLevel = levelMeter(audioContext, mic);
  const agentLevel = levelMeter(audioContext, agentStream);
  const state = {
    speechStart: null,
    lastVoice: null,
    spokeEnough: false,
    agentAudible: false,
    agentLastVoice: -Infinity,
  };
  const tick = () => measure(state, micLevel(), agentLevel(), performance.now());
  call.timers.push(setInterval(tick, METER_INTERVAL_MS));
}

function measure(state, mic, agent, now) {
  if (agent > AGENT_THRESHOLD) {
    if (!state.agentAudible) onAgentStarted(state, now);
    state.agentAudible = true;
    state.agentLastVoice = now;
  } else if (state.agentAudible && now - state.agentLastVoice > PAUSE_MS) {
    state.agentAudible = false;
  }
  // While the agent is audible, the microphone also hears it through the speakers.
  if (state.agentAudible) return;
  if (mic > MIC_THRESHOLD) {
    state.speechStart ??= now;
    state.lastVoice = now;
    if (now - state.speechStart >= MIN_SPEECH_MS) state.spokeEnough = true;
  } else if (state.speechStart !== null && now - state.lastVoice > PAUSE_MS) {
    state.speechStart = null;
  }
}

function onAgentStarted(state, now) {
  if (state.spokeEnough && state.lastVoice !== null) {
    const latency = Math.round(now - state.lastVoice);
    if (latency <= MAX_LATENCY_MS) reportLatency(latency);
  }
  state.spokeEnough = false;
  state.speechStart = null;
  state.lastVoice = null;
}

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : Math.round((sorted[middle - 1] + sorted[middle]) / 2);
}

function reportLatency(milliseconds) {
  latencies.push(milliseconds);
  latencyLine.textContent =
    `Latence voix à voix, mesurée par le navigateur : ${milliseconds} ms ` +
    `(médiane ${median(latencies)} ms sur ${latencies.length} réponses).`;
  if (call?.channel?.readyState === "open") {
    call.channel.send(JSON.stringify({ type: "listener-latency", voice_to_voice_ms: milliseconds }));
  }
}

callButton.addEventListener("click", () => (call ? endCall("Appel terminé.") : startCall()));
refreshStatus();
