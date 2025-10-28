// Animal detection using Teachable Machine Image model
const MODEL_URL = "https://teachablemachine.withgoogle.com/models/dABMcxK9Q/";

// Global application state
const state = {
  model: null,
  webcam: null,
  labelContainer: null,
  maxPredictions: 0,
  isRunning: false,
};

// Load the image model and setup the webcam
async function init() {
  if (state.isRunning) {
    resetApp();
    return;
  }

  try {
    // Update status
    updateStatus("loading model...");

    // Load the model and metadata
    const modelURL = MODEL_URL + "model.json";
    const metadataURL = MODEL_URL + "metadata.json";
    state.model = await tmImage.load(modelURL, metadataURL);
    state.maxPredictions = state.model.getTotalClasses();

    // Setup webcam
    const flip = true; // whether to flip the webcam
    state.webcam = new tmImage.Webcam(400, 400, flip);

    updateStatus("requesting camera access...");
    await state.webcam.setup(); // request access to the webcam
    await state.webcam.play();

    // Setup webcam display
    document
      .getElementById("webcam-container")
      .appendChild(state.webcam.canvas);

    // Setup prediction labels
    state.labelContainer = document.getElementById("label-container");
    state.labelContainer.innerHTML = "";
    for (let i = 0; i < state.maxPredictions; i++) {
      const div = document.createElement("div");
      div.className = "prediction-label";
      state.labelContainer.appendChild(div);
    }

    // Start the application
    state.isRunning = true;
    updateStatus("running");
    document.getElementById("start-button").textContent = "Reset";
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

// Run prediction on the current webcam frame
async function predict() {
  if (!state.model || !state.webcam) return;

  try {
    const predictions = await state.model.predict(state.webcam.canvas);

    predictions.forEach((prediction, idx) => {
      const probability = prediction.probability * 100;
      const label = `${prediction.className}: ${probability.toFixed(1)}%`;
      const element = state.labelContainer.childNodes[idx];

      element.innerHTML = label;
      element.classList.toggle("highlight", probability > 80);
    });
  } catch (error) {
    console.error("Prediction error:", error);
    updateStatus("prediction error");
  }
}

// Reset the application state
function resetApp() {
  if (state.webcam) {
    state.webcam.stop();
  }

  document.getElementById("webcam-container").innerHTML = "";
  document.getElementById("label-container").innerHTML = "";
  document.getElementById("start-button").textContent = "Start";

  state.model = null;
  state.webcam = null;
  state.labelContainer = null;
  state.maxPredictions = 0;
  state.isRunning = false;

  updateStatus("waiting to start");
}

// Update the status message
function updateStatus(message) {
  document.querySelector(".status").textContent = `Status: ${message}`;
}

// Initialize when the document is loaded
document.addEventListener("DOMContentLoaded", () => {
  const startButton = document.getElementById("start-button");
  if (startButton) {
    startButton.addEventListener("click", () => {
      if (state.isRunning) {
        resetApp();
      } else {
        init();
      }
    });
  }
});
