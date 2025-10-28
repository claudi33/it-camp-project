
// Rock Paper Scissors game using Teachable Machine Pose model
const MODEL_URL = "https://teachablemachine.withgoogle.com/models/fYd65Ft9M/";

// Application state
const state = {
    model: null,
    webcam: null,
    ctx: null,
    labelContainer: null,
    maxPredictions: 0,
    latestPrediction: null,
    isRunning: false,
    // Game state
    firstSign: null,
    secondSign: null,
    captureThreshold: 0.95 // 95% confidence required for capture
};

// Utility functions
function normalizeClassName(name) {
    if (!name) return name;
    const n = name.toString().toLowerCase();
    if (n.includes("schere") || n.includes("sciss")) return "Schere";
    if (n.includes("stein") || n.includes("rock")) return "Stein";
    if (n.includes("papier") || n.includes("paper")) return "Papier";
    return name.charAt(0).toUpperCase() + name.slice(1);
}

function decideWinner(a, b) {
    if (!a || !b) return null;
    if (a === b) return "tie";
    if (a === "Schere" && b === "Papier") return "first";
    if (a === "Papier" && b === "Stein") return "first";
    if (a === "Stein" && b === "Schere") return "first";
    return "second";
}

function updateStatus(text) {
    const status = document.getElementById("status");
    if (status) status.textContent = `Status: ${text}`;
}

function showResult(text) {
    const res = document.getElementById("result");
    if (res) res.innerHTML = text;
}

// Initialize model and webcam
async function init() {
    if (state.isRunning) {
        resetApp();
        return;
    }

    if (typeof tmPose === "undefined") {
        alert("Teachable Machine pose library not found. Make sure the CDN scripts are included.");
        return;
    }

    try {
        updateStatus("Loading model...");
        
        // Load the model
        const modelURL = MODEL_URL + "model.json";
        const metadataURL = MODEL_URL + "metadata.json";
        state.model = await tmPose.load(modelURL, metadataURL);
        state.maxPredictions = state.model.getTotalClasses();

        // Setup webcam
        const size = 320;
        const flip = true;
        state.webcam = new tmPose.Webcam(size, size, flip);
        
        updateStatus("Requesting camera access...");
        await state.webcam.setup();
        await state.webcam.play();

        // Setup canvas for pose drawing
        const canvas = document.getElementById("canvas");
        if (canvas) {
            canvas.width = size;
            canvas.height = size;
            state.ctx = canvas.getContext("2d");
        }

        // Setup prediction labels
        state.labelContainer = document.getElementById("label-container");
        if (state.labelContainer) {
            state.labelContainer.innerHTML = "";
            for (let i = 0; i < state.maxPredictions; i++) {
                const div = document.createElement("div");
                div.className = "label";
                state.labelContainer.appendChild(div);
            }
        }

        // Enable capture button and update UI
        const captureBtn = document.getElementById("capture-button");
        if (captureBtn) captureBtn.disabled = false;

        state.isRunning = true;
        document.getElementById("start-button").textContent = "Reset";
        updateStatus("Model ready — show a sign (Schere / Stein / Papier)");
        window.requestAnimationFrame(loop);

    } catch (error) {
        console.error("Initialization error:", error);
        updateStatus("error - " + error.message);
        resetApp();
    }
}

// Animation loop
async function loop() {
    if (!state.isRunning) return;
    state.webcam.update();
    await predict();
    window.requestAnimationFrame(loop);
}

// Prediction function
async function predict() {
    if (!state.model || !state.webcam) return;

    try {
        const { pose, posenetOutput } = await state.model.estimatePose(state.webcam.canvas);
        const predictions = await state.model.predict(posenetOutput);

        // Find the prediction with highest confidence
        let topPrediction = null;
        predictions.forEach((prediction, idx) => {
            const label = `${prediction.className}: ${(prediction.probability * 100).toFixed(1)}%`;
            if (state.labelContainer && state.labelContainer.childNodes[idx]) {
                state.labelContainer.childNodes[idx].innerHTML = label;
            }
            if (!topPrediction || prediction.probability > topPrediction.probability) {
                topPrediction = prediction;
            }
        });

        state.latestPrediction = topPrediction;
        drawPose(pose);

    } catch (error) {
        console.error("Prediction error:", error);
    }
}

// Handle manual capture
function handleCapture() {
    if (!state.latestPrediction || !state.latestPrediction.probability) {
        updateStatus("No prediction yet.");
        return;
    }

    if (state.latestPrediction.probability < state.captureThreshold) {
        updateStatus(`Confidence too low (${(state.latestPrediction.probability * 100).toFixed(0)}%). Show a clearer sign.`);
        return;
    }

    // Reset if round is finished
    if (state.firstSign && state.secondSign) {
        resetGameForNextRound();
        return;
    }

    const normalized = normalizeClassName(state.latestPrediction.className);

    if (!state.firstSign) {
        state.firstSign = normalized;
        updateStatus(`First sign captured: ${state.firstSign}. Make the second sign and click 'Capture' again.`);
        return;
    }

    if (!state.secondSign) {
        state.secondSign = normalized;
        updateStatus(`Second sign captured: ${state.secondSign}. Calculating winner...`);
        computeAndShowResult();
    }
}

// Compute and display game result
function computeAndShowResult() {
    if (!state.firstSign || !state.secondSign) return;
    
    const winner = decideWinner(state.firstSign, state.secondSign);
    if (winner === "tie") {
        showResult(`<strong>Unentschieden</strong> — beide haben ${state.firstSign} gespielt.`);
        updateStatus("Unentschieden");
        return;
    }

    const winnerSign = winner === "first" ? state.firstSign : state.secondSign;
    showResult(`<strong>${winnerSign} hat gewonnen!</strong> (${state.firstSign} vs ${state.secondSign})`);
    updateStatus(`Spiel beendet — ${winnerSign} gewinnt.`);
}

// Reset game for next round
function resetGameForNextRound() {
    state.firstSign = null;
    state.secondSign = null;
    state.latestPrediction = null;
    updateStatus("Ready for new round — make the first sign and click 'Capture'.");
    showResult("");
}

// Draw pose on canvas
function drawPose(pose) {
    if (!state.webcam || !state.ctx) return;
    
    state.ctx.drawImage(state.webcam.canvas, 0, 0);
    if (pose) {
        const minPartConfidence = 0.5;
        tmPose.drawKeypoints(pose.keypoints, minPartConfidence, state.ctx);
        tmPose.drawSkeleton(pose.keypoints, minPartConfidence, state.ctx);
    }
}

// Reset application state
function resetApp() {
    if (state.webcam) {
        state.webcam.stop();
    }

    // Clear canvas
    if (state.ctx && document.getElementById("canvas")) {
        state.ctx.clearRect(0, 0, document.getElementById("canvas").width, document.getElementById("canvas").height);
    }

    // Reset all state
    state.isRunning = false;
    state.model = null;
    state.webcam = null;
    state.latestPrediction = null;
    state.firstSign = null;
    state.secondSign = null;

    // Update UI
    updateStatus("waiting to start");
    showResult("");
    document.getElementById("start-button").textContent = "Start";
    const captureBtn = document.getElementById("capture-button");
    if (captureBtn) captureBtn.disabled = true;
}

// Initialize event listeners
document.addEventListener("DOMContentLoaded", () => {
    // Start button
    const startBtn = document.getElementById("start-button");
    if (startBtn) {
        startBtn.addEventListener("click", () => {
            if (state.isRunning) {
                resetApp();
            } else {
                init();
            }
        });
    }

    // Capture button
    const captureBtn = document.getElementById("capture-button");
    if (captureBtn) {
        captureBtn.addEventListener("click", handleCapture);
    }
});
